const fixed=(v,n=3)=>v===''||v==null?'—':Number(v).toFixed(n)
const money=v=>'€'+fixed(v,2)
const safe=v=>String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const chartNotes={
 baseline_comparison:['Baseline vs. optimized','Read across each row. A higher silhouette and a lower Davies–Bouldin score indicate better separation.'],
 cluster_sizes:['Group sizes','Compare how bookings are distributed across the groups in each model.'],
 development_search:['Choosing group counts','Look for the bend in K-Means inertia. Compare GMM information criteria only within the same feature space.'],
 kmeans_baseline_projections:['K-Means · baseline','The four baseline groups provide a reference for the selected model.'],
 kmeans_optimized_projections:['K-Means · optimized','Look for the larger parties and the difference between short and long stays.'],
 gmm_baseline_projections:['GMM · baseline','The baseline divides bookings into four components. Overlapping regions indicate similar profiles.'],
 gmm_optimized_projections:['GMM · optimized','Lead time and stay length separate advance bookings from near-arrival bookings.'],
 gmm_uncertainty:['GMM uncertainty','A maximum membership near 0.5 means the two components are almost equally plausible.'],
 stability:['Group stability','Check how consistently the same bookings stay together across repeated fits.'],
 baseline_tree:['Baseline dendrogram','Ward linkage merges groups that add the least within-group variation. The baseline uses four groups.'],
 optimized_tree:['Selected dendrogram','Average linkage measures distances between members of two groups. The selected cut gives two groups.'],
 baseline_pca:['Baseline · PCA','The four colours show the baseline groups projected onto two principal components.'],
 optimized_pca:['Selected model · PCA','The smaller group contains larger parties on average. Both axes summarize the original five features.']
}
const chartHints={
 'Distributions of numeric fields':'Look at the typical values and spread of each booking variable.',
 'Booking categories':'Compare the frequency of each category across reservations.',
 'Skew and long tails':'A long tail shows where a few bookings have unusually high or low values.',
 'Outliers by field':'Values beyond the whiskers deserve a closer look before deciding how to handle them.',
 'Confusion matrices':'The diagonal shows correct decisions. The other cells show missed cancellations and false alarms.',
 'ROC curves':'Compare the true-positive rate at the same false-positive rate.',
 'Precision and recall':'Recall measures how many cancellations were found. Precision measures how many alerts were correct.',
 'Baseline and tuned results':'Compare each model with its tuned version. Lower prediction errors are better.',
 'PCA trade-off':'Compare prediction errors before and after reducing the number of features.',
 'Training times':'Compare the computational cost of fitting the different models.'
}
function figures(items){
 return '<hotel-charts class="plate" aria-label="Chart gallery">'+items.map(([label,path],i)=>{
  const key=path.split('/').pop().split('.')[0]
  const [title,note]=chartNotes[key]||[label,chartHints[label]||'']
  return `<button data-src="${path}" data-note="${note}" aria-pressed="${!i}"><span>${String(i+1).padStart(2,'0')}</span><b>${safe(title)}</b></button>`
 }).join('')+'</hotel-charts>'
}
customElements.define('hotel-charts',class extends HTMLElement{
 connectedCallback(){
  if(this.querySelector('figure'))return
  const choices=[...this.children]
  this.innerHTML=`<aside><small>Figure index</small><div></div></aside>
   <figure><header><h2 aria-live="polite"></h2><button class="expand">Expand ↗</button></header>
   <button class="print" aria-label="Enlarge chart"><img loading="lazy"></button><figcaption></figcaption></figure>
   <dialog class="viewer" aria-label="Expanded chart"><header><b></b><button class="zoom">Zoom in</button><button class="close">Close ×</button></header><div><img></div></dialog>`
  const find=s=>this.querySelector(s),rail=find('aside div'),box=find('dialog'),pic=find('figure img'),big=find('dialog img')
  rail.append(...choices)
  function show(btn){
   choices.forEach(b=>b.setAttribute('aria-pressed',b===btn))
   const title=btn.querySelector('b').textContent
   find('h2').textContent=find('dialog b').textContent=pic.alt=big.alt=title
   pic.src=btn.dataset.src
   find('figcaption').textContent=btn.dataset.note
   if(rail.scrollWidth>rail.clientWidth)rail.scrollLeft+=btn.getBoundingClientRect().left-rail.getBoundingClientRect().left
  }
  choices.forEach(btn=>btn.onclick=()=>show(btn))
  show(choices[0])
  function zoom(on){
   box.classList.toggle('magnified',on)
   find('.zoom').textContent=on?'Fit chart':'Zoom in'
   big.parentElement.scrollTo(0,0)
  }
  find('.expand').onclick=find('.print').onclick=()=>{big.src=pic.src;zoom(false);box.showModal()}
  find('.zoom').onclick=big.onclick=()=>zoom(!box.classList.contains('magnified'))
  find('.close').onclick=()=>box.close()
  box.onclick=e=>{if(e.target===box)box.close()}
 }
})
function analysisFigures(){
 return figures([['Distributions of numeric fields','../outputs/figures/fig03_numeric_distributions.png'],
 ['Booking categories','../outputs/figures/fig04_categorical_distributions.png'],
 ['Skew and long tails','../outputs/figures/fig11_skewed_variables.png'],
 ['Outliers by field','../outputs/figures/fig12_outlier_boxplots.png']])
}
function models(){
 const cls=task===1
 const group=cls?'classification':'regression'
 const rows=reports[group], best=rows[0]
 const heading=cls?['Accuracy','Precision','Recall','F1','ROC AUC','Inputs']:['MAE','MSE','RMSE','R²']
 const root='../outputs/supervised_comparison/'+group+'/'
 app.innerHTML='<small>02 / Supervised learning</small><h1>Model comparison</h1><p>Five-fold development averages. Times are in seconds and vary by hardware.</p>'
 tabs(['Room rate','Cancellation'],task,i=>{task=i;models()})
 app.insertAdjacentHTML('beforeend',`<div class="panel feature row"><div><small>Selected model</small><h2>${best.configuration}</h2>
 <p>${cls?'Highest cancellation F1 · '+percent(best.val_f1_mean):'Lowest RMSE · '+money(best.rmse)}</p></div><a href="#booking" class="primary">Test a booking →</a></div>`+
 table(['Configuration',...heading,'Fit (s)','Search (s)'],rows.map(r=>[r.configuration,...(cls?
 [percent(r.val_accuracy_mean),percent(r.val_precision_mean),percent(r.val_recall_mean),fixed(r.val_f1_mean,4),fixed(r.val_roc_auc_mean,4),r.model_input_features]:
 [money(r.mae),fixed(r.mse,2),money(r.rmse),fixed(r.r2)]),fixed(cls?r.fit_seconds_mean:r.fit_seconds,2),fixed(r.search_seconds,1)]))+
 '<p>Fit time per fold. Missing values appear as dashes. <a href="#tuning">Inspect settings and search scores ↗</a></p>'+
 '<h2>Final test results</h2><p>Models were selected by cross-validation before testing.</p>'+
 table(['Model','Bookings',...heading.filter(h=>h!=='Inputs')],reports.tests[group].map(r=>[
  safe(r.model_name),fmt(+r.test_records),...(cls?
  [percent(r.test_accuracy),percent(r.test_precision),percent(r.test_recall),fixed(r.test_f1,4),fixed(r.test_roc_auc,4)]:
  [money(r.test_mae),fixed(r.test_mse,2),money(r.test_rmse),fixed(r.test_r2)])]))+
 figures((cls?[['Confusion matrices','04_confusion_matrices'],['ROC curves','05_roc_curves'],['Precision and recall','06_precision_recall_curves']]:
 [['Baseline and tuned results','03_baseline_vs_tuned'],['PCA trade-off','06_pca_tradeoff'],['Training times','05_runtime']]).map(([label,file])=>[label,root+file+'.svg'])))
}
function tuning(){
 const names=Object.keys(reports.searches)
 app.innerHTML=`<small>04 / Parameter search</small><h1>Tuning results</h1>
 <div class="row heading"><label for="search">Experiment</label><select id="search">${names.map(n=>'<option>'+n+'</option>').join('')}</select></div><section id="trials"></section>`
 const selector=app.querySelector('#search')
 function show(){
  const name=selector.value,rows=reports.searches[name]
  const hierarchy=name==='Hierarchical',cluster=hierarchy||['K-Means','GMM'].includes(name)
  const chosen=cluster?rows.find(r=>hierarchy?r[0]===reports.clusters.find(c=>c.model==='hierarchical_optimized').configuration:r[4]===reports.selection[name==='GMM'?'gmm':'kmeans']):rows[0]
  const criterion=hierarchy?'Maximize the lower validation silhouette across both shared views, requiring at least 1% in every group. Break ties by lower worst Davies-Bouldin then fewer groups. One tree fit per set of cuts.':
   cluster?'Validation in the behaviour reference. Single groups have no separation score. '+reports.rationale[name==='GMM'?'gmm':'kmeans']:
   name.startsWith('ADR')?'Minimize mean validation RMSE in euros across five folds.':'Maximize mean cancellation F1 across five validation folds.'
  const headings=cluster?['Parameters','Silhouette','Davies–Bouldin','Fit (s)',hierarchy?'Eligible':'Run']:['Parameters',name.startsWith('ADR')?'RMSE (€)':'F1','Mean fit (s)']
  document.querySelector('#trials').innerHTML=`<div class="panel feature"><small>${rows.length} trials · selected settings</small><h3>${safe(chosen[0])}</h3><p>${safe(criterion)}</p></div>`+
    table(headings,rows.map(r=>[(r===chosen?'★ ':'')+safe(r[0]),fixed(r[1],4),fixed(r[2],4),...(cluster?[fixed(r[3]),safe(r[4])]:[])]))
 }
 selector.onchange=show
 show()
}
let algorithm=0
function segments(){
 app.innerHTML='<small>03 / Booking profiles</small><h1>Guest segments</h1>'
 tabs(['Comparison','K-Means & GMM','Hierarchical'],algorithm,i=>{algorithm=i;segments()})
 const add=html=>app.insertAdjacentHTML('beforeend',html)
 if(algorithm===0){
  add(`<div class="row heading"><label for="scope">Evaluation population</label>
   <select id="scope"><option value="complete_descriptive_in_sample">79,163 · Descriptive</option><option value="reused_validation">9,499 · Reused validation</option></select></div>
   <section id="compare"></section>`)
  const scope=app.querySelector('#scope')
  scope.onchange=()=>{
   const full=scope.selectedIndex===0
   const rows=reports.clusters.filter(r=>r.scope===scope.value).sort((a,b)=>a.model.localeCompare(b.model))
   const scores=space=>table(['Model','Groups','Fit rows','Fit (s)','Silhouette ↑','Davies–Bouldin ↓','Calinski–Harabasz ↑'],
    rows.filter(r=>r.space===space).map(r=>[r.model.replace('kmeans','K-Means').replace('gmm','GMM').replace('hierarchical','Hierarchical').replace('_',' · '),
    r.k,fmt(+r.fit_rows),fixed(r.fit_seconds),fixed(r.silhouette,4),fixed(r.davies_bouldin),fixed(r.calinski_harabasz,1)]))
   app.querySelector('#compare').innerHTML=`<p>${full?'Descriptive analysis of 79,163 bookings with a positive guest count. K-Means and GMM fitted this cohort.':'These 9,499 bookings informed model selection. K-Means and GMM fitted 44,329 development rows.'} Neither view is an independent test. The hierarchy extends a 5,000-booking tree by nearest centroid.</p>
    <details><summary>Scoring method</summary><p>Each table uses identical booking IDs and a fixed 3,000-booking silhouette sample. The other two metrics cover the selected population. Fit times exclude preprocessing and may reflect different computers.</p></details>
    <h2>Booking behaviour</h2>${scores('behaviour_reference')}
    <h2>Mixed features</h2>${scores('mixed_reference')}
    <div class="panel feature"><h2>What the groups tell us</h2><p>Hierarchical clustering separates a small, larger-party group. Its strong silhouette comes with a broad majority group (${full?'95.7':'95.6'}%). K-Means offers four profiles for service planning. GMM gives two timing groups with probabilities for uncertain bookings.</p>
    <p>On the full cohort, GMM leads on Calinski–Harabasz in both views. Hierarchical leads on silhouette and Davies–Bouldin.</p></div>
    <details><summary>Native metrics and model settings</summary><p>Each model uses its own feature space here. Avoid ranking these scores across spaces.</p>${scores('native')}${table(['Model','Configuration'],rows.filter(r=>r.space==='native').map(r=>[r.model,r.configuration]))}</details>`
  }
  scope.onchange()
 }else if(algorithm===1){
  add(`<p>K-Means uses lead time, nights, guests, weekend share and special requests. GMM uses log-scaled lead time and nights with diagonal covariance. Neither optimized model uses PCA for fitting.</p>
   <a class="primary" target="_blank" rel="noopener" href="../outputs/clustering/completion/index.html">Explore groups and profiles ↗</a>
   <p>Compare AIC and BIC only within the same feature representation.</p>`+
   figures(['baseline_comparison','cluster_sizes','development_search','kmeans_baseline_projections','kmeans_optimized_projections','gmm_baseline_projections','gmm_optimized_projections','gmm_uncertainty','stability'].map(n=>[n.replaceAll('_',' '),'../outputs/clustering/completion/figures/'+n+'.png'])))
 }else{
  add('<p>Ward linkage with four groups is the baseline. Average linkage with two groups was selected from 30 trials. Both use Euclidean distance and the same five transformed booking features as optimized K-Means. PCA is for display only.</p><p>Full-cohort averages in original units. Larger parties average 3.57 guests and book closer to arrival. Check room capacity and special requests for this segment.</p>')
  const names=['Early · few requests','Short stays','Early · more requests','Larger parties','Main group','Larger parties']
  add(table(['Version','Group','Bookings','Share','Lead days','Nights','Guests','Requests'],reports.sizes.map((r,i)=>[r.role,r.cluster+' · '+names[i],fmt(+r.count),percent(r.share),...[r.LeadTime,r.TotalNights,r.TotalGuestsObserved,r.TotalOfSpecialRequests].map(v=>fixed(v,2))]))+
   figures(['baseline_tree','optimized_tree','baseline_pca','optimized_pca'].map(n=>[n.replace('_tree',' dendrogram').replace('_pca',' PCA'),'hierarchy/'+n+'.png'])))
 }
}
