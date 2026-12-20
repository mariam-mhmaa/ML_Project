(()=>{
// --- Read and format the saved results ---
// The saved validation rankings and the pre-test selection flags have separate roles.
//We get the saved team results from reports.js which gui/build.py prepares
const study=reports.study
const pct=(x,d=2)=>fixed(100*x,d)+'%'
//A change from 80 percent to 85 percent is a gain of 5 percentage points
const pp=x=>fixed(100*x,2)+' pp'
const seconds=x=>+x>0?fixed(x,2)+' s':'—'
const minutes=x=>+x>0?fixed(x/60,2)+' min':'—'
const byId=(rows,id)=>rows.find(r=>r.id===id)
//We use the model chosen during validation even if another model did better on the test data
const selected=rows=>rows.find(r=>r.selected)
const clsFields=['accuracy','precision','recall','f1','roc_auc','average_precision']
const regFields=['mae','mse','rmse','r2']
const namesFor=cls=>cls?['Accuracy','Precision','Recall','F1','ROC-AUC','Avg. precision']:['MAE (€)','MSE (€²)','RMSE (€)','R²']
const fieldsFor=cls=>cls?clsFields:regFields
//We use the right column for each metric and can also show how much it varied across folds
const cvKey=(cls,m,sd=false)=>cls?'val_'+m+(sd?'_std':'_mean'):m+(sd?'_std':'')
const metricText=(cls,m,v,sd=false)=>cls?(sd?pp(v):pct(v)):fixed(v,m==='r2'?4:2)
const fold=(title,body)=>`<details><summary>${title}</summary>${body}</details>`
const block=(heading,body)=>`<section class="study-section"><h2>${heading}</h2>${body}</section>`
// --- Label each model ---
//We turn the saved model details into a readable label
function modelLabel(r){
 const [family,variant]=r.id.split('_')
 return `<span class="family ${family}">${r.configuration.replace(/ (baseline|tuned|\+ PCA|\+ LDA)$/,'')}</span> <span class="variant ${variant}">${['pca','lda'].includes(variant)?variant.toUpperCase():variant}</span>`
}
// --- Build the score table ---
//We use one table for both tasks and change the columns to match the task
function scoreTable(rows,cls,test=false,sd=false){
 const fields=fieldsFor(cls)
 const values=rows.map(r=>fields.map(m=>+(test?r.test['test_'+m]:r[cvKey(cls,m,sd)])))
 const best=fields.map((m,i)=>(cls||m==='r2'?Math.max:Math.min)(...values.map(v=>v[i])))
 const head=['Configuration',...namesFor(cls)].map((h,i)=>`<th><button data-column="${i}" data-order="${i&&(!cls&&i<4)?1:-1}">${h} ↕</button></th>`).join('')
 const body=rows.map((r,j)=>`<tr><td data-value="${r.configuration}">${modelLabel(r)}${r.selected&&!sd?'<small class="picked">CV selection</small>':''}</td>`+
 fields.map((m,i)=>`<td data-value="${values[j][i]}" class="${!sd&&best[i]===values[j][i]?'leading':''}">${metricText(cls,m,values[j][i],sd)}</td>`).join('')+'</tr>').join('')
 return `<div class="panel scroll"><table class="scores"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`
}
// --- Sort by a score ---
//Clicking a heading changes the order on screen without changing the saved rankings
function sortScores(btn){
 const t=btn.closest('table'),body=t.tBodies[0],i=+btn.dataset.column
 const order=btn.parentNode.getAttribute('aria-sort')==='ascending'?-1:btn.parentNode.hasAttribute('aria-sort')?1:+btn.dataset.order
 const value=r=>r.cells[i].dataset.value
 body.append(...Array.from(body.rows).sort((a,b)=>order*(i?value(a)-value(b):value(a).localeCompare(value(b)))))
 t.querySelectorAll('th').forEach(h=>h.removeAttribute('aria-sort'))
 btn.parentNode.setAttribute('aria-sort',order>0?'ascending':'descending')
}
// --- Pick the graphs for this task ---
//We pick the graphs for the task and the set of bookings being viewed
function galleryFor(cls,test,numbers){
 const taskName=cls?'classification':'regression'
 const folder=test?'plots/'+taskName+'_':'../outputs/supervised_comparison/'+taskName+'/'
 const entries=test?[
  [cls?'01_test_f1':'01_test_rmse',cls?'Test F1':'Test RMSE','The selection was frozen before evaluating these bookings.'],
  ['02_test_metrics','Test metrics','Each score comes from one reserved test population.'],
  ['03_validation_vs_test','Validation vs. test','Compare the development mean with the single test score.'],
  ...(cls?[['04_test_confusion_matrices','Test errors','See the exact counts in the error breakdown.'],['05_test_roc_curves','Test ROC curves','Compare detection rates for a given false alarm rate.'],['06_test_precision_recall_curves','Test precision and recall','Higher precision means fewer incorrect cancellation alerts.']]:
  [['04_test_baseline_vs_tuned','Baseline vs. tuned','These are fixed configurations evaluated after tuning.'],['05_test_prediction_errors','Nightly rate errors','Inspect the spread of errors across bookings.']])
 ]:cls?[
 ['01_validation_f1','Validation F1','F1 balances precision and recall for canceled bookings.'],
 ['02_validation_metrics','Validation metrics','Compare the five-fold averages across the same configurations.'],
 ['03_generalization','Generalization','A smaller training–validation gap indicates less overfitting.'],
 ['04_confusion_matrices','All validation errors','Each booking contributes one out-of-fold prediction.'],
 ['05_roc_curves','ROC curves','ROC compares discrimination across decision thresholds.'],
 ['06_precision_recall_curves','Precision and recall','Detecting more cancellations can increase false alerts.'],
 ['07_search_scores','Search results','Each trial was evaluated using five folds.']
 ]:[
 ['01_validation_rmse','Validation RMSE','Lower RMSE indicates smaller errors with more weight on large misses.'],
 ['02_validation_metrics','Validation metrics','MAE and RMSE are measured in euros per night.'],
 ['03_baseline_vs_tuned','Effect of tuning','Compare each tuned configuration with its own baseline.'],
 ['04_generalization','Generalization','The gap compares validation and training RMSE.'],
 ['05_runtime','Computational cost','Fit and search durations depend on hardware.'],
 ['06_pca_tradeoff','Ridge with PCA','Compare model size, error and fitting time.']]
 return figures(numbers.map(i=>{const [file,title,note]=entries[i-1];chartHints[title]=note;return [title,folder+file+'.svg']}))
}
// --- Count correct and incorrect predictions ---
//For cancellation we count correct decisions, false alarms and missed cancellations
function confusion(rows,test){
 const key=test?'':'oof_'
 const data=rows.map(r=>['tn','fp','fn','tp'].map(k=>+(test?r.test[k]:r[key+k])))
 const count=data[0].reduce((a,b)=>a+b)
 return block(test?'Test errors':'Validation errors',`<p>${test?'Reserved test':'Pooled out-of-fold validation'} · ${fmt(count)} bookings per model</p>
 <label>Configuration <select id="errors"><option value="all">All configurations</option>${rows.map((r,i)=>`<option value="${i}">${r.configuration}</option>`).join('')}</select></label>
 <div id="matrix"></div>
 <p>True negatives are correctly predicted stays. False positives are stays flagged as cancellations. False negatives are missed cancellations. True positives are correctly predicted cancellations.</p>`+
 galleryFor(true,test,[4]))
}
// --- Show the confusion matrix ---
//We can view all the counts together or inspect a single model
function showMatrix(rows,test){
 const val=app.querySelector('#errors').value
 const values=r=>['tn','fp','fn','tp'].map(k=>fmt(+(test?r.test[k]:r['oof_'+k])))
 const matrix=app.querySelector('#matrix')
 if(val==='all')matrix.innerHTML=table(['Configuration','Correct stay · TN','False alert · FP','Missed · FN','Correct cancellation · TP'],rows.map(r=>[modelLabel(r),...values(r)]))
 else{
  const [tn,fp,fn,tp]=values(rows[+val])
  matrix.innerHTML=table(['Actual outcome','Predicted stay','Predicted cancellation'],[['Stayed','TN · '+tn,'FP · '+fp],['Canceled','FN · '+fn,'TP · '+tp]])
 }
}
// --- Compare cancellation cutoffs ---
//The curves show how the results change when we change the cutoff for predicting cancellation
function curves(test){
 return block('Threshold analysis','<p>ROC compares detection and false alarm rates across thresholds. Precision–recall shows how many cancellation alerts are correct as detection increases. Average precision weights precision by recall increments. Trapezoidal PR-AUC instead interpolates between points.</p><div class="curve-pair">'+galleryFor(true,test,[5])+galleryFor(true,test,[6])+'</div>')
}
// --- Show the model settings ---
//We display the settings used in the saved experiment
function settings(r){
 return Object.entries(r.params).map(([key,v])=>safe(key.replace(/^.*__/,'')+' = '+(v??'None'))).join(' · ')
}
// --- Compare each model before and after tuning ---
//We match each model with its own baseline to see what tuning changed
function changes(rows,cls){
 const families=rows.filter(r=>r.id.endsWith('baseline')).map(b=>[b,byId(rows,b.id.replace('baseline','tuned'))])
 const body=cls?table(['Family','Baseline F1','Tuned F1','Gain','Baseline gap','Tuned gap'],families.map(([b,t])=>
 [b.configuration.replace(' baseline',''),pct(b.val_f1_mean),pct(t.val_f1_mean),pp(t.val_f1_mean-b.val_f1_mean),pp(b.f1_gap),pp(t.f1_gap)])):
 table(['Family','Baseline RMSE','Tuned RMSE','Reduction'],study.changes.filter(r=>r.metric==='rmse').map(r=>
 [byId(rows,({random_forest:'rf',decision_tree:'dt',ridge:'ridge'})[r.model]+'_tuned').configuration.replace(' tuned',''),money(r.baseline),money(r.tuned),fixed(r.reduction_percent,2)+'%']))
 return block('Baseline vs. tuned',body+(cls?
 '<p>Gaps are training F1 minus validation F1, in percentage points. Decision Tree gained the most F1. The gaps narrowed for both tree models, consistent with less overfitting.</p>'+galleryFor(true,false,[3]):
 '<p>Ridge kept its default regularization strength. Decision Tree reduced RMSE while increasing MAE. Larger errors carry more weight in RMSE, so the two measures can move in opposite directions.</p>'+
 table(['Decision Tree','Training RMSE','Validation RMSE','Gap'],rows.filter(r=>r.train_rmse!=='').map(r=>[modelLabel(r),money(r.train_rmse),money(r.rmse),money(r.rmse_gap)]))+
 '<p>The tuned tree fits training bookings less closely, but its error on validation bookings falls. That narrows the generalization gap.</p>'+galleryFor(false,false,[3,4])))
}
// --- Compare search times ---
//We show how much time the search took alongside the change in score
function cost(rows,cls){
 const tuned=rows.filter(r=>!r.id.endsWith('baseline'))
 const summary=cls?`<label>Search <select id="method"><option value="">All searches</option>${tuned.map(r=>`<option value="${r.id}">${r.configuration}</option>`).join('')}</select></label><div id="methods"></div>`:
 table(['Configuration','CV RMSE','Mean fit per fold','Search duration'],rows.map(r=>[modelLabel(r),money(r.rmse),seconds(r.fit_seconds),minutes(r.search_seconds)]))
 return block(cls?'Hyperparameter optimization':'Training cost and settings',summary+
 fold('Selected hyperparameters',table(['Configuration','Settings'],tuned.map(r=>[modelLabel(r),settings(r)])))+
 '<p>Training times vary by hardware. A dash means no recorded search. <a href="#tuning">Inspect individual trials ↗</a></p>'+galleryFor(cls,false,[cls?7:5]))
}
// --- Show the search methods ---
//We organize the tuning methods and settings by model
function methodRows(rows){
 const id=app.querySelector('#method').value
 app.querySelector('#methods').innerHTML=table(['Configuration','Candidates','Search','Criterion','Best CV F1','Duration'],rows.filter(r=>r.method&&(!id||r.id===id)).map(r=>[modelLabel(r),r.candidates,r.method==='grid'?'GridSearchCV':'RandomizedSearchCV','F1',pct(r.val_f1_mean),minutes(r.search_seconds)]))+
  (id?'<p class="search-settings"><b>Selected settings</b> '+settings(byId(rows,id))+'</p>':'')
}
// --- Compare results with fewer features ---
//We compare the original inputs with fewer features to see how the scores changed
function reduction(cls){
 const rows=cls?study.lr:study.ridge
 const dims=rows.map(r=>+(cls?r.model_input_features:r.model_input_dimensions))
 const labels=cls?['Tuned LR','LR + PCA','LR + LDA']:['Tuned Ridge','Ridge + PCA']
 const title=cls?'Logistic Regression (LR)':'Ridge Regression'
 const score=cls?'val_f1_mean':'rmse'
 const graph=cls?'plots/05_pca_tradeoff.svg':'plots/pca_ridge.png'
 const effect=cls?pp(rows[0][score]-rows[1][score]):pct(rows[1][score]/rows[0][score]-1)
 const summary=cls?`PCA removes ${pct(1-dims[1]/dims[0])} of the inputs at a cost of ${effect} in validation F1. Original LR leads on F1. LDA has the highest recall and lowest precision. Binary classification allows one discriminant axis because LDA has at most C − 1 axes for C classes.`:
 `PCA removes ${pct(1-dims[1]/dims[0])} of the inputs. Validation RMSE rises by ${effect}. Keeping almost all input variance can still discard information useful for predicting the nightly rate.`
 const metricRows=sd=>fieldsFor(cls).map((m,i)=>[namesFor(cls)[i],...rows.map(r=>metricText(cls,m,r[cvKey(cls,m,sd)],sd))])
 const results=table(['Validation metric',...labels],[['Input dimensions',...dims],['Reduction',...dims.map((v,i)=>i?pct(1-v/dims[0]):'—')],...metricRows(false),['Mean CV fit',...rows.map(r=>seconds(r.fit_seconds_mean||r.fit_seconds))],
 ...cls?[]:[['Selected alpha',...rows.map(r=>byId(study.regression,r.configuration==='Ridge tuned'?'ridge_tuned':'ridge_pca').params.model__alpha)],['Explained variance','—',study.ridgeCurve.find(r=>+r[0]===dims[1])[1]+'%']]])
 const curve=cls?table(['Components','Explained variance','Best CV F1','Original CV F1'],study.lrCurve.map(r=>[r.components,pct(r.variance),pct(r.best_f1,4),pct(rows[0].val_f1_mean,4)])):
 table(['Components','Explained variance','CV RMSE'],[...study.ridgeCurve.map(([k,v,y])=>[k,v+'%',money(y)]),['Original · '+dims[0],'100%',money(rows[0].rmse)]])
 const [prev,last]=study.lrCurve.slice(-2)
 const note=cls?`Variance comes from the full-development PCA fit. F1 comes from five-fold validation. Moving from ${prev.components} to ${last.components} components adds just ${fixed((last.best_f1-prev.best_f1)*100,4)} percentage points to F1. The selected setting has the highest mean F1 among PCA trials.`:'Ridge without PCA has the lowest validation RMSE. The reduced model fits slightly faster per fold but required a longer search.'
 chartHints['Component selection']=note
 const plot=figures([['Component selection',graph],...cls?[]:[['Ridge trade-offs','../outputs/supervised_comparison/regression/06_pca_tradeoff.svg']]])
 return block(title,`<div class="dimension-flow"><div><small>Booking predictors</small><strong>${study.predictors}</strong></div><span>Encoding →</span><div><small>Encoded features</small><strong>${dims[0]}</strong></div><span>Model inputs →</span><div class="branches">${dims.map((v,i)=>`<div><small>${labels[i]}</small><strong>${v}</strong></div>`).join('')}</div></div><p>Preprocessing and one-hot encoding expand the selected source predictors into the full-development feature set. Each model uses the indicated number of inputs.</p>`+results+
 fold('Cross-validation standard deviations',table(['Fold variation'+(cls?' · pp':''),...labels],metricRows(true)))+'<p>'+summary+'</p>')+
 block('PCA component selection',curve+'<p>'+note+'</p>'+plot)+
 (cls?block('Computational cost',table(['Training measure',...labels],[
 ['Mean CV pipeline fit',...rows.map(r=>seconds(r.fit_seconds_mean))],
 ['Full-development refit',...rows.map(r=>seconds(r.refit_full_fit_seconds))],
 ['Search duration',...rows.map(r=>minutes(r.search_seconds))],
 ['Candidates',...rows.map(r=>byId(study.classification,r.id).candidates)]])+
 '<p>Fewer estimator inputs can still mean longer training because the pipeline must also fit the transformation. These times measure training, not prediction.</p>'+
 fold('Best Logistic Regression settings',table(['Setting',...labels],[...['C','l1_ratio','class_weight'].map(key=>[key.replace('_',' '),...rows.map(r=>byId(study.classification,r.id).params['model__'+key])]),['Components','—',...dims.slice(1)]]))):
 block('Computational cost',table(['Configuration','Mean CV fit','Search'],rows.map(r=>[r.configuration,seconds(r.fit_seconds),minutes(r.search_seconds)]))))
}
// --- Explain the model choice ---
//We explain why the team picked this model using validation results
function decision(cls,test){
 const r=selected(cls?study.classification:study.regression)
 const val=cls?pct(r.val_f1_mean)+' F1':money(r.rmse)+' RMSE'
 const final=cls?pct(r.test.test_f1)+' F1':money(r.test.test_rmse)+' RMSE'
 return `<div class="panel decision"><small>${cls?'Cancellation':'Nightly rate'} · CV selection</small><h2>${r.configuration}</h2><div>${cls?'Highest mean CV F1':'Lowest mean CV RMSE'} <b>${val}</b></div>${test?'<div>Final test <b>'+final+'</b></div>':'<a href="#booking">Test a booking ↗</a>'}</div>`
}
// --- Show validation or test results ---
//We keep validation and final test scores separate so the test results do not decide the winner
function evaluation(cls,test){
 const rows=cls?study.classification:study.regression
 const notes=cls?'Tuned Random Forest leads on F1. Baseline Random Forest has the highest precision, while tuned Decision Tree detects the largest share of cancellations.':
 'RMSE penalizes large misses more heavily than MAE. R² measures the share of variation explained.'
 const headline=test?`Reserved test · ${fmt(+rows[0].test.test_records)} bookings`:'Five-fold validation'
 const caption=test?(cls?'The positive class is a canceled booking.':'Only bookings with at least one night were eligible for ADR evaluation.'):
 cls?'Ranked by mean F1. The selected forest also leads on accuracy, ROC-AUC and average precision.':'Ranked by mean RMSE in euros per night. Lower error is better.'
 return (test?'':decision(cls,false))+
 block(headline,'<p>'+caption+'</p>'+scoreTable(rows,cls,test)+
 (test?'':fold('Fold-to-fold standard deviations'+(cls?' · percentage points':''),scoreTable(rows,cls,false,true)))+
 '<p>'+notes+'</p>'+galleryFor(cls,test,test?(cls?[1,2,3]:[1,2,3,4,5]):[1,2]))+
 (test?'':changes(rows,cls))+(cls?confusion(rows,test)+curves(test):'')+(test?'':cost(rows,cls))
}
let studyPage=0,studyTask=0
// --- Build the Models page ---
//This is where the Models page chooses which comparison to show
function models(){
 const test=studyPage===3,reduced=studyPage===2
 const cls=test||reduced?studyTask===0:studyPage===0
 app.innerHTML='<small>02 / Supervised learning</small><h1>Model comparison</h1>'
 tabs(['Classification','Regression','Dimensionality reduction','Final test'],studyPage,i=>{studyPage=i;models()})
 const switches=(test||reduced)?`<div class="switches">${['Classification','Regression'].map((v,i)=>`<button data-task="${i}" aria-pressed="${studyTask===i}">${v}</button>`).join('')}</div>`:''
 const summary=test?`<div class="final-summary"><small>Selected models</small><p>Both models were selected by cross-validation before the reserved test set was evaluated.</p><div class="decisions">${decision(true,true)+decision(false,true)}</div></div>`:''
 app.insertAdjacentHTML('beforeend','<div class="study">'+summary+switches+(reduced?reduction(cls):evaluation(cls,test))+'</div>')
 app.querySelectorAll('[data-task]').forEach(b=>b.onclick=()=>{studyTask=+b.dataset.task;models()})
 app.querySelectorAll('[data-column]').forEach(b=>b.onclick=()=>sortScores(b))
 if(!reduced&&cls){
  app.querySelector('#errors').onchange=()=>showMatrix(study.classification,test)
  showMatrix(study.classification,test)
  if(!test){
   app.querySelector('#method').onchange=()=>methodRows(study.classification)
   methodRows(study.classification)
  }
 }
}

//We make models available to route in app.js
window.models=models
})()
