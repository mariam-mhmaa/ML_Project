// Presentation only: all numbers come from the recorded evidence endpoint.
let clusteringEvidenceRequest=null
const evidenceNumber=(value,digits=4)=>value===''||value==null?'—':fixed(value,digits)
const evidenceCount=value=>fmt(Number(value))
const evidencePercent=value=>fixed(100*Number(value),2)+'%'
const evidenceRole=role=>role.replace('C · proposed for review','C · tied alternative · not selected')

function loadClusteringEvidence(){
 if(!clusteringEvidenceRequest){
  clusteringEvidenceRequest=fetch('/api/clustering/evidence').then(response=>{
   if(!response.ok)throw Error('Published clustering evidence could not be loaded.')
   return response.json()
  }).catch(error=>{clusteringEvidenceRequest=null;throw error})
 }
 return clusteringEvidenceRequest
}

async function clusteringEvidence(){
 const mount=app.querySelector('#clustering-evidence')
 mount.innerHTML='<p role="status">Loading recorded clustering evidence…</p>'
 try{
  const data=await loadClusteringEvidence()
  // Navigation may have changed while the request was in flight.
  if(!mount.isConnected)return
  renderClusteringEvidence(mount,data)
 }catch(error){
  if(!mount.isConnected)return
  mount.innerHTML='<p role="alert">'+safe(error.message)+'</p><button id="retry-evidence">Retry</button>'
  mount.querySelector('#retry-evidence').onclick=clusteringEvidence
 }
}

function renderClusteringEvidence(mount,data){
 const km=data.approved.kmeans,gmm=data.approved.gmm
 mount.innerHTML=`<div class="clustering-evidence">
  <div class="panel feature"><small>Final decision · investigation complete</small><h2>Approved configurations retained</h2>
   <p>The supplementary study informs the explanation of these models. Alternative configurations remain experimental evidence.</p>
   <div class="evidence-cards">
    <article><h3>K-Means · ${km.k} groups</h3><p>K-Means++ · ${km.parameters.n_init} starts · Lloyd<br>Five features · request and weekend weights 0.65</p>
     <p>Reused-validation behaviour Silhouette <strong>${evidenceNumber(km.metrics.behaviour_reference.silhouette)}</strong></p></article>
    <article><h3>GMM · ${gmm.k} components</h3><p>Diagonal covariance · regularization ${gmm.parameters.reg_covar}<br>Two timing features · ${gmm.parameters.n_init} kmeans starts</p>
     <p>Reused-validation behaviour Silhouette <strong>${evidenceNumber(gmm.metrics.behaviour_reference.silhouette)}</strong></p></article>
   </div>
   <p>No change to the published full-cohort models, assignments or metrics follows from this study.</p>
  </div>
  <p class="evidence-scope">${evidenceCount(data.population.fit_rows)} fitting bookings · ${evidenceCount(data.population.validation_rows)} reused validation bookings · identical ${evidenceCount(data.population.silhouette_panel_rows)}-booking Silhouette panel. These are development results, not an independent test.</p>
  <div class="evidence-links"><a class="primary" target="_blank" rel="noopener" href="/outputs/clustering/final_investigation/index.html">Open full supplementary dashboard ↗</a>
   <a target="_blank" rel="noopener" href="/outputs/clustering/completion/index.html">Approved cluster explorer ↗</a></div>
  <section class="study-section"><h2>Experimental figures</h2>
   <p>${data.summary.trial_roles} recorded trial roles (${data.summary.distinct_configurations} distinct configurations). The staged search adds count, initialization, covariance, regularization, controlled-baseline, weight, stability and cancellation evidence.</p>
   <label>Figure collection <select id="evidence-collection">${Object.keys(data.figures).map(name=>'<option>'+safe(name)+'</option>').join('')}</select></label>
   <div id="evidence-gallery"></div><p>Use the existing Expand and Zoom controls for full-resolution inspection. Supplementary figures also have vector SVG downloads in the full dashboard.</p>
  </section>
  <section class="study-section"><h2>Read the comparisons in a consistent space</h2>
   <label>Common evaluation space <select id="evidence-space"><option value="behaviour_reference">Booking behaviour</option><option value="mixed_reference">Mixed features</option></select></label>
   <details><summary>Controlled A/B/C comparisons</summary><p>A uses original features and original settings. B changes only the features. C investigates estimator settings on the selected features. K-Means B and retained C are identical.</p><div id="evidence-controls"></div>
    <p>For GMM, the tied model improves common separation but the retained diagonal model has better BIC, validation likelihood and common CH. The historical recommendation did not automatically change the final selection.</p></details>
   <details><summary>Feature-weight sensitivity</summary><p>Each initial control changes one weight on the approved four-group, ten-start K-Means. Coordinates multiply by √weight, giving that weight in squared distance.</p><div id="evidence-weights"></div>
    <p>Weight 1 modestly improves separation; weekend changes have little effect. Both final weights remain 0.65. These results do not establish 0.65 as uniquely optimal. Inertia is not ranked across changed weights.</p></details>
   <details><summary>Recorded parameter trials · ${data.summary.trial_roles} records</summary>
    <label>Algorithm <select id="evidence-algorithm"><option value="all">K-Means and GMM</option><option value="kmeans">K-Means</option><option value="gmm">GMM</option></select></label>
    <p>K-Means: counts 2–10, both initializations and 1/10/20 starts at shortlisted counts; Lloyd fixed. GMM: components 1–8, four covariances and regularization refinement, with three kmeans starts. This is a staged search, not every Cartesian combination.</p><div id="evidence-trials"></div>
    <p>One-component GMM separation metrics are not applicable. AIC/BIC and native objectives require compatible feature representations. Reused and supplementary fit origins are explicitly recorded.</p></details>
  </section>
  <section class="study-section"><h2>Cancellation after clustering</h2><p id="evidence-overall"></p>
   <details><summary>Cancellation by approved full-cohort cluster</summary><div id="evidence-cancellations"></div></details>
   <details><summary>Recorded requests and cancellation</summary><div id="evidence-requests"></div></details>
   <p>Outcomes were joined after the outcome-blind candidate review. Cancellation and ADR were not used for fitting or selection. Requests can be added later, and cancellation may limit the opportunity to accumulate them. These associations do not establish causation or booking-creation availability. Counts four and five have only 198 and 26 bookings.</p>
  </section>
  <details><summary>Configuration justification and existing temporal limitations</summary>
   <p>Four-group K-Means retains party and service distinctions; twenty starts change behaviour Silhouette only from 0.19891 to 0.19912. Coarser counts can score better but merge those distinctions. Approved K-Means minimum fitting-subset ARI is 0.99334; approved GMM is 0.97486.</p>
   <p>The existing retrospective scheduled-arrival review gives approved GMM behaviour Silhouette 0.281–0.317, with improvements over its baseline across common metrics. Approved K-Means gives 0.132–0.192; its baseline has higher behaviour Silhouette in three of four variants and higher mixed Silhouette in all four. Selected K-Means retains better behaviour DBI/CH and useful profiles.</p>
   <p>Original fifteen-input grouping does not prevent distinct bookings sharing a reduced vector. Such equality is not itself proof of booking-ID leakage. Historical test scores belong to earlier archived models; neither reused validation nor full-cohort descriptions are a fresh test.</p>
   <p><a target="_blank" rel="noopener" href="/outputs/clustering/robustness_review/review.md">Read the preserved temporal review ↗</a></p>
  </details>
 </div>`
 const find=selector=>mount.querySelector(selector)
 function showFigures(){
  const pictures=data.figures[find('#evidence-collection').value]
  pictures.forEach(picture=>{chartHints[picture.title]=picture.note})
  find('#evidence-gallery').innerHTML=pictures.length?figures(pictures.map(picture=>[picture.title,picture.path])):'<p>No published figures in this collection.</p>'
 }
 function showQuality(){
  const space=find('#evidence-space').value
  const rows=data.controls.filter(row=>row.space===space)
  find('#evidence-controls').innerHTML=table(['Algorithm','Configuration','Silhouette ↑','Davies–Bouldin ↓','Calinski–Harabasz ↑'],rows.map(row=>[
   row.algorithm,safe(evidenceRole(row.role)),evidenceNumber(row.silhouette),evidenceNumber(row.davies_bouldin),evidenceNumber(row.calinski_harabasz,1)]))
  find('#evidence-weights').innerHTML=table(['Requests / weekend','Status','Silhouette ↑','Davies–Bouldin ↓','Calinski–Harabasz ↑'],data.weights.map(row=>[
   row.request+' / '+row.weekend,row.id===km.id?'Final retained weights':'One-factor experiment',evidenceNumber(row.metrics[space].silhouette),evidenceNumber(row.metrics[space].davies_bouldin),evidenceNumber(row.metrics[space].calinski_harabasz,1)]))
  showTrials()
 }
 function showTrials(){
  const space=find('#evidence-space').value,algorithm=find('#evidence-algorithm').value
  const rows=data.trials.filter(row=>algorithm==='all'||row.algorithm===algorithm)
  find('#evidence-trials').innerHTML=table(['Recorded configuration','K','Silhouette ↑','DBI ↓','CH ↑','BIC ↓','Fit (s)','Origin'],rows.map(row=>[
   safe(row.id)+(row.id===km.id||row.id===gmm.id?' · FINAL':''),row.k,evidenceNumber(row.metrics[space].silhouette),
   evidenceNumber(row.metrics[space].davies_bouldin),evidenceNumber(row.metrics[space].calinski_harabasz,1),evidenceNumber(row.bic,2),
   evidenceNumber(row.fit_seconds,3),row.origin.startsWith('Reused')?'Original matching trial':'Supplementary fit']))
 }
 const eligible=data.cancellations.overall.find(row=>row.population==='Eligible segmentation cohort')
 find('#evidence-overall').textContent=evidencePercent(eligible.cancellation_rate)+' cancellation among '+evidenceCount(eligible.bookings)+' eligible bookings. These summaries use the approved full-cohort assignments and are descriptive.'
 find('#evidence-cancellations').innerHTML=table(['Algorithm','Approved segment','Bookings','Cancellation rate'],data.cancellations.clusters.map(row=>[
  row.algorithm,safe(row.name),evidenceCount(row.bookings),evidencePercent(row.cancellation_rate)]))
 find('#evidence-requests').innerHTML=table(['Recorded requests','Bookings','Cancellation rate'],data.cancellations.requests.map(row=>[
  row.special_requests,evidenceCount(row.bookings),evidencePercent(row.cancellation_rate)]))
 find('#evidence-collection').onchange=showFigures
 find('#evidence-space').onchange=showQuality
 find('#evidence-algorithm').onchange=showTrials
 showFigures()
 showQuality()
}
