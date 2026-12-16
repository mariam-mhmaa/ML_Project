// Optional Node.js 18+: run from repo root. Reads development results only.
import fs from 'node:fs';
import path from 'node:path';
const base='outputs/classification/milestone2/';
const names=["random_forest/baseline/summary.csv","random_forest/tuned/summary.csv","logistic_regression/baseline/summary.csv","logistic_regression/tuned/summary.csv","dimensionality_reduction/pca/summary.csv","dimensionality_reduction/lda/summary.csv","random_forest/tuned/search_results.csv","logistic_regression/tuned/search_results.csv","dimensionality_reduction/pca/search_results.csv","dimensionality_reduction/lda/search_results.csv","dimensionality_reduction/pca/pca_explained_variance.csv"];
function build(input,manifest){
const dirs=["random_forest/baseline","random_forest/tuned","logistic_regression/baseline","logistic_regression/tuned","dimensionality_reduction/pca","dimensionality_reduction/lda"],ids=["rf_baseline","rf_tuned","lr_baseline","lr_tuned","lr_pca","lr_lda"],labels=["RF baseline","RF tuned","LR baseline","LR tuned","LR + PCA","LR + LDA"],colors=["#8391a2","#087e79","#8391a2","#386cb0","#7956aa","#b87532"],base="outputs/classification/milestone2/comparison/";
const parse=s=>{let rows=[],a=[],v="",q=false;for(let i=0;i<s.length;i++){let ch=s[i];if(ch==='"'){if(q&&s[i+1]==='"'){v+='"';i++}else q=!q;continue}if(ch===","&&!q){a.push(v);v=""}else if(ch==="\n"&&!q){a.push(v);rows.push(a);a=[];v=""}else if(ch!=="\r")v+=ch}if(v||a.length){a.push(v);rows.push(a)}const h=rows.shift();return rows.filter(r=>r.length===h.length).map(r=>Object.fromEntries(r.map((v,i)=>[h[i],v])))};
const r=dirs.map((d,i)=>({id:ids[i],...parse(input[d+"/summary.csv"])[0]})),s=[1,3,4,5].map(i=>({i,rows:parse(input[dirs[i]+"/search_results.csv"])})),v= parse(input[dirs[4]+"/pca_explained_variance.csv"]);
const n=(a,k)=>Number(a[k]),p=x=>(100*x).toFixed(2),f=x=>Number(x).toFixed(4);
// Common team reporting convention: population standard deviation from the
// saved fold scores, not a new experiment. Historical summaries stay intact.
for(let i=0;i<r.length;i++){
  const folds=parse(input[dirs[i]+"/fold_metrics.csv"]);
  if(folds.length!==5)throw Error("Expected five saved folds");
  for(const metric of ["accuracy","precision","recall","f1","roc_auc","average_precision"]){
    for(const part of ["train","val"]){
      let k=part+"_"+metric, values=folds.map(a=>n(a,k));
      let mean=values.reduce((a,b)=>a+b,0)/values.length;
      if(Math.abs(mean-n(r[i],k+"_mean"))>1e-12)throw Error("Fold mean mismatch: "+k);
      r[i][k+"_std"]=Math.sqrt(values.reduce((a,b)=>a+(b-mean)**2,0)/values.length);
    }
  }
}

// The selected configurations were actually trained on the final pipelines.
// Use the measured replay F1/SD and new full-fit timings; retain recorded
// search-stage metrics/timing with explicit provenance.
if(manifest.status!=="PASS"||manifest.test_data_used!==false||manifest.search_performed!==false||
   manifest.selected_member2_candidate!=="rf_tuned"||Object.keys(manifest.artifacts).length!==6)
  throw Error("A successful six-model refit manifest is required");
const verified=ids.map((id,i)=>{
  const artifact=manifest.artifacts[id],v=artifact.cv_verification;
  const folds=parse(input[dirs[i]+"/fold_metrics.csv"]).sort((a,b)=>n(a,"fold")-n(b,"fold"));
  if(!artifact.reload_check || !v.all_classes_identical || v.changed_predictions!==0 ||
     v.max_probability_absolute_difference>1e-7 ||
     v.f1_by_fold.length!==5 ||
     v.f1_by_fold.some((score,k)=>Math.abs(score-n(folds[k],"val_f1"))>1e-12) ||
     Math.abs(v.mean_f1-n(r[i],"val_f1_mean"))>1e-12 ||
     Math.abs(v.population_std-n(r[i],"val_f1_std"))>1e-12 ||
     !Number.isFinite(artifact.full_fit_seconds) || artifact.full_fit_seconds<=0)
    throw Error("Refit verification mismatch: "+id);
  r[i].val_f1_mean=v.mean_f1;
  r[i].val_f1_std=v.population_std;
  r[i].refit_full_fit_seconds=artifact.full_fit_seconds;
  return {id,fold_1_f1:v.f1_by_fold[0],fold_2_f1:v.f1_by_fold[1],fold_3_f1:v.f1_by_fold[2],
          fold_4_f1:v.f1_by_fold[3],fold_5_f1:v.f1_by_fold[4],mean_f1:v.mean_f1,
          population_std:v.population_std,changed_predictions:v.changed_predictions,
          max_probability_absolute_difference:v.max_probability_absolute_difference,
          full_fit_seconds:artifact.full_fit_seconds,reload_check:artifact.reload_check};
});
if(s.some((a,j)=>a.rows.length!==[40,24,120,24][j]||Math.abs(Math.max(...a.rows.map(b=>n(b,"mean_test_score")))-n(r[a.i],"val_f1_mean"))>1e-10))throw Error("Search evidence mismatch");
if(r.some(a=>["oof_tn","oof_fp","oof_fn","oof_tp"].reduce((t,k)=>t+n(a,k),0)!==63329||n(a,"oof_tp")+n(a,"oof_fn")!==26462||n(a,"folds")!==5))throw Error("Summary count mismatch");
const pc=[10,25,50,100,200].map(k=>{let a=s[2].rows.filter(b=>n(b,"param_reduction__n_components")===k).sort((a,b)=>n(b,"mean_test_score")-n(a,"mean_test_score"))[0];return {components:k,variance:n(v[k-1],"cumulative_explained_variance"),best_f1:n(a,"mean_test_score"),train_f1:n(a,"mean_train_score"),gap:n(a,"train_validation_f1_gap"),C:a.param_model__C,l1_ratio:a.param_model__l1_ratio,class_weight:a.param_model__class_weight,rank:a.rank_test_score}});
const csv=(cols,rr)=>cols.join(",")+"\n"+rr.map(a=>cols.map(k=>{let t=String(a[k]??"");return /[,"\n]/.test(t)?'"'+t.replaceAll('"','""')+'"':t}).join(",")).join("\n")+"\n";
const e=t=>String(t).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;"),text=(x,y,t,a="")=>`<text x="${x}" y="${y}" ${a}>${e(t)}</text>`,rect=(x,y,w,h,c)=>`<rect x="${x}" y="${y}" width="${Math.max(0,w)}" height="${h}" rx="3" fill="${c}"/>`,line=(x,y,x2,y2,c="#dce3ea",a="")=>`<line x1="${x}" y1="${y}" x2="${x2}" y2="${y2}" stroke="${c}" ${a}/>`,svg=(w,h,t,sub,b)=>`<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" role="img"><title>${e(t)}</title><desc>${e(sub)}</desc><rect width="100%" height="100%" fill="white"/><g font-family="Arial,Helvetica,sans-serif" fill="#203243" font-size="14">${text(26,32,t,'font-size="22" font-weight="bold"')}${text(26,55,sub,'font-size="12" fill="#526677"')}${b}</g></svg>\n`;
const files={},put=(name,c)=>files[base+name]=c;
const cols=["id","experiment","val_accuracy_mean","val_accuracy_std","val_precision_mean","val_precision_std","val_recall_mean","val_recall_std","val_f1_mean","val_f1_std","val_roc_auc_mean","val_roc_auc_std","val_average_precision_mean","val_average_precision_std","train_f1_mean","f1_gap","oof_tn","oof_fp","oof_fn","oof_tp","encoded_features","model_input_features","fit_seconds_mean","full_fit_seconds","search_seconds","refit_full_fit_seconds"];
put("verified_refit_metrics.csv",csv(Object.keys(verified[0]),verified));
put("report_metrics.csv",csv(cols,r));put("report_lr_representations.csv",csv(cols,r.slice(3)));put("pca_component_tradeoff.csv",csv(Object.keys(pc[0]),pc));
put("search_overview.csv",csv(["id","candidates","folds","search_fits","best_f1","search_seconds","best_params"],s.map(a=>({id:ids[a.i],candidates:a.rows.length,folds:5,search_fits:a.rows.length*5,best_f1:n(r[a.i],"val_f1_mean"),search_seconds:n(r[a.i],"search_seconds"),best_params:a.rows.sort((a,b)=>n(b,"mean_test_score")-n(a,"mean_test_score"))[0].params}))));
let b="";for(let i=0;i<6;i++){let y=95+i*56,m=n(r[i],"val_f1_mean"),sd=n(r[i],"val_f1_std");b+=text(26,y+20,labels[i],'font-weight="bold"')+rect(180,y,550*m,27,colors[i])+line(180+550*(m-sd),y+13,180+550*(m+sd),y+13,"#172b3b",'stroke-width="2"')+line(180+550*(m-sd),y+8,180+550*(m-sd),y+18,"#172b3b")+line(180+550*(m+sd),y+8,180+550*(m+sd),y+18,"#172b3b")+text(800,y+20,p(m)+"%",'text-anchor="end" font-weight="bold"')}
for(let j=0;j<=5;j++)b+=text(180+110*j,445,20*j+"%",'text-anchor="middle" font-size="12"');put("01_validation_f1.svg",svg(830,465,"Validation F1 across all six experiments","Verified selected configurations; five grouped folds. Whiskers = population SD, not confidence intervals.",b));
b="";const keys=["val_accuracy_mean","val_precision_mean","val_recall_mean","val_f1_mean","val_roc_auc_mean","val_average_precision_mean"],heads=["Accuracy","Precision","Recall","F1","ROC-AUC","Avg precision"];
for(let j=0;j<6;j++)b+=text(210+j*100,92,heads[j],'text-anchor="middle" font-size="12" font-weight="bold"');
for(let i=0;i<6;i++){let y=106+i*52;b+=text(26,y+27,labels[i],'font-weight="bold"');for(let j=0;j<6;j++){let a=n(r[i],keys[j]),best=a===Math.max(...r.map(z=>n(z,keys[j])));b+=rect(164+j*100,y,92,40,best?"#d5eee9":"#eef2f6")+text(210+j*100,y+25,p(a)+"%",`text-anchor="middle" ${best?'font-weight="bold" fill="#075e59"':""}`)}}put("02_validation_metrics.svg",svg(790,440,"Validation metric comparison","Fold means; teal cells mark the highest value among the six configurations.",b));
b="";for(let i=0;i<6;i++){let y=100+i*56,t=n(r[i],"train_f1_mean"),m=n(r[i],"val_f1_mean");b+=text(26,y+22,labels[i],'font-weight="bold"')+rect(180,y,505*t,14,"#8a98aa")+rect(180,y+18,505*m,14,colors[i])+text(695,y+12,p(t)+"%",'font-size="12"')+text(695,y+30,p(m)+"%",'font-size="12"')+text(825,y+22,p(t-m)+" pp",'text-anchor="end" font-weight="bold"')}b+=text(180,83,"Gray = training; colored = validation",'font-size="12"')+text(825,83,"F1 gap",'text-anchor="end" font-size="12"');put("03_generalization.svg",svg(850,455,"Training versus validation F1","Recorded evaluation runs; validation F1 reproduced by final configurations.",b));
b="";for(let i=0;i<6;i++){let x=26+(i%3)*270,y=90+Math.floor(i/3)*190;b+=text(x,y,labels[i],'font-weight="bold" font-size="16"')+text(x+143,y+19,"Predicted 0 / 1",'font-size="12" text-anchor="middle"')+text(x,y+54,"Actual 0",'font-size="11"')+text(x,y+110,"Actual 1",'font-size="11"');for(let j=0;j<4;j++){let a=x+67+j%2*76,z=y+27+Math.floor(j/2)*56,k=["tn","fp","fn","tp"][j];b+=rect(a,z,72,52,j===0||j===3?"#d5eee9":"#f8e4d2")+text(a+36,z+18,k.toUpperCase(),'font-size="11" text-anchor="middle"')+text(a+36,z+38,n(r[i],"oof_"+k).toLocaleString("en-US"),'font-weight="bold" text-anchor="middle"')}}put("04_confusion_matrices.svg",svg(825,465,"Pooled out-of-fold confusion matrices","63,329 development rows per model; class 1 = canceled. Not independent test results.",b));
b="";const x=k=>65+k/200*330,y=a=>235-a*145,xx=k=>470+k/200*330,yy=a=>235-(a-.6)/.2*145;for(let a of [0,.25,.5,.75,1])b+=line(65,y(a),395,y(a))+text(55,y(a)+4,Math.round(a*100)+"%",'text-anchor="end" font-size="11"');for(let a of [.6,.65,.7,.75,.8])b+=line(470,yy(a),800,yy(a))+text(460,yy(a)+4,a.toFixed(2),'text-anchor="end" font-size="11"');
b+=`<polyline fill="none" stroke="#087e79" stroke-width="3" points="${v.map(a=>x(n(a,"component"))+","+y(n(a,"cumulative_explained_variance"))).join(" ")}"/><polyline fill="none" stroke="#7956aa" stroke-width="3" points="${pc.map(a=>xx(a.components)+","+yy(a.best_f1)).join(" ")}"/>`+line(470,yy(n(r[3],"val_f1_mean")),800,yy(n(r[3],"val_f1_mean")),"#386cb0",'stroke-dasharray="6 4"');for(let a of [0,50,100,150,200])b+=text(x(a),252,a,'text-anchor="middle" font-size="11"')+text(xx(a),252,a,'text-anchor="middle" font-size="11"');for(let a of pc)b+=`<circle cx="${xx(a.components)}" cy="${yy(a.best_f1)}" r="4" fill="#7956aa"/>`;b+=text(65,79,"Cumulative explained variance",'font-weight="bold"')+text(470,79,"Best validation F1",'font-weight="bold"')+text(230,275,"Components",'text-anchor="middle" font-size="12"')+text(635,275,"Components",'text-anchor="middle" font-size="12"')+text(470,300,"Dashed = original tuned LR",'font-size="12"');put("05_pca_tradeoff.svg",svg(830,320,"PCA: variance retention versus F1","Variance from full-development fit; F1 from fold-local search.",b));
b="";for(let i=0;i<6;i++){let y=100+i*50;b+=text(26,y+20,labels[i],'font-weight="bold"')+rect(180,y,250*n(r[i],"model_input_features")/605,26,colors[i])+text(440,y+18,n(r[i],"model_input_features"),'font-size="13"')+rect(510,y,220*n(r[i],"refit_full_fit_seconds")/Math.max(...r.map(z=>n(z,"refit_full_fit_seconds"))),26,colors[i])+text(810,y+18,n(r[i],"refit_full_fit_seconds").toFixed(2)+" s",'text-anchor="end" font-weight="bold"')}b+=text(180,85,"Classifier input dimensions",'font-weight="bold" font-size="12"')+text(510,85,"Full-development refit time",'font-weight="bold" font-size="12"');put("06_dimensions_runtime.svg",svg(835,415,"Compression and computational cost","Full-development fit. Times include preprocessing and reduction; not inference times.",b));
b="";for(let j=0;j<4;j++){let a=s[j],y=100+j*65,rr=a.rows.map(z=>n(z,"mean_test_score")).sort((a,b)=>a-b),xx=z=>180+(z-.5)/.35*610;b+=text(26,y+18,labels[a.i],'font-weight="bold"')+line(180,y+12,790,y+12);for(let k=0;k<rr.length;k++)b+=`<circle cx="${xx(rr[k])}" cy="${y+12+(k%5-2)*4}" r="2.5" fill="${colors[a.i]}" opacity=".55"/>`;b+=`<circle cx="${xx(rr.at(-1))}" cy="${y+12}" r="5" fill="${colors[a.i]}"/>`+text(810,y+18,f(rr.at(-1)),'text-anchor="end" font-weight="bold"')}for(let a of [.5,.6,.7,.8,.85])b+=text(180+(a-.5)/.35*610,365,a.toFixed(2),'text-anchor="middle" font-size="11"');put("07_search_scores.svg",svg(840,390,"Hyperparameter search results","All 208 tested configurations; dot = mean validation F1.",b));
const node=(x,y,w,h,t,c="#edf3f6")=>rect(x,y,w,h,c)+text(x+w/2,y+h/2+5,t,'text-anchor="middle" font-weight="bold" font-size="13"');b=node(240,80,350,42,"H2 cleaned data: 79,162 rows")+line(415,122,415,142,"#60758a")+line(207,142,635,142,"#60758a")+line(207,142,207,160,"#60758a")+line(635,142,635,160,"#60758a")+node(25,160,365,45,"Development: 63,329 rows / 5 grouped folds")+node(475,160,320,45,"Reserved test: 15,833 rows","#f8e4d2")+text(635,225,"Not opened during development",'text-anchor="middle" font-size="12"')+line(207,205,207,240,"#60758a")+node(25,240,365,45,"23 predictors + IsCanceled target")+line(207,285,207,310,"#60758a")+node(25,310,365,45,"Fold-local imputation + encoding (605 full fit)")+line(207,355,207,380,"#60758a")+line(103,380,733,380,"#60758a");["RF: unscaled numerics","LR: scaled numerics","Scaled LR + PCA: 200","Scaled LR + LDA: 1"].forEach((a,i)=>{let x=8+i*210;b+=line(x+95,380,x+95,400,"#60758a")+node(x,400,190,44,a)+line(x+95,444,x+95,465,"#60758a")});b+=line(103,465,733,465,"#60758a")+line(415,465,415,482,"#60758a")+node(180,482,470,42,"Select on mean CV F1; refit on development data","#d5eee9");put("00_workflow.svg",svg(830,545,"Classification development workflow","Outer split groups complete rows; CV groups identical selected predictor vectors.",b));
return files;
}
const input=Object.fromEntries([...names,...names.filter(p=>p.endsWith("/summary.csv")).map(p=>p.replace("summary.csv","fold_metrics.csv"))].map(p=>[p,fs.readFileSync(base+p,'utf8')]));
const manifest=JSON.parse(fs.readFileSync("outputs/classification/milestone2_shared/integration/refit_manifest.json","utf8"));
for(const [p,c] of Object.entries(build(input,manifest))){fs.mkdirSync(path.dirname(p),{recursive:true});fs.writeFileSync(p,c);}
console.log('Report diagrams and comparison CSVs regenerated.');
