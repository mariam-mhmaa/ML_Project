/* Actual application scripts with a DOM test double and the live local API.
 * Start main.py --no-browser, then: node tests/check_clustering_gui.cjs
 * Browser layout and native interaction are separate checks.
 */
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');

async function verify(base='http://127.0.0.1:8382',reportFolder=null){
 const root=path.resolve(__dirname,'..'),nodes=new Map(),components=new Map();let generation=0,tabs=[];
 class Element{
  constructor(id,tag='div'){
   this.id=id;this.tag=tag;this.html='';this.textContent='';this.options=[];this._value='';this.generation=generation;this.attributes={};this.clusterButtons=[];
   const classes=new Set();this.classList={toggle(name,on){const enabled=on===undefined?!classes.has(name):on;if(enabled)classes.add(name);else classes.delete(name);return enabled;},contains:name=>classes.has(name)};
   this.style={values:{},setProperty(name,value){this.values[name]=value;}};
  }
  get isConnected(){return this.generation===generation;}
  get value(){return this._value;}
  set value(value){this._value=String(value);this.selectedIndex=Math.max(0,this.options.findIndex(option=>option.value===this._value));}
  set innerHTML(value){
   if(this.id==='app'){generation++;nodes.clear();nodes.set('app',this);this.generation=generation;tabs=[];}
   this.html=String(value);parse(this.html);if(this.tag==='select')this.setOptions(this.html);
   this.clusterButtons=[...this.html.matchAll(/<button([^>]*data-cluster="(\d+)"[^>]*)>/g)].map(match=>{
    const button=new Element('choice');button.dataset={cluster:match[2]};button.setAttribute('aria-pressed',match[1].match(/aria-pressed="([^"]*)"/)?.[1]??'false');return button;
   });
  }
  get innerHTML(){return this.html;}
  setOptions(content){
   this.options=[...content.matchAll(/<option([^>]*)>([^<]*)<\/option>/g)].map(option=>({value:option[1].match(/value="([^"]*)"/)?.[1]??option[2],text:option[2],selected:/\bselected\b/.test(option[1])}));
   this.value=this.options.find(option=>option.selected)?.value??this.options[0]?.value??'';
  }
  insertAdjacentHTML(position,value){this.html+=value;parse(value);}
  querySelector(selector){if(selector.startsWith('#'))return nodes.get(selector.slice(1));throw Error('Unhandled selector '+selector);}
  querySelectorAll(selector){
   if(selector==='.tabs button')return tabs;
   if(selector==='[data-cluster]')return [...(nodes.get('cluster-distribution')?.clusterButtons??[]),...(nodes.get('cluster-legend')?.clusterButtons??[])];
   if(['[data-task]','[data-column]'].includes(selector))return [];
   throw Error('Unhandled selector '+selector);
  }
  setAttribute(name,value){this.attributes[name]=String(value);}
  getAttribute(name){return this.attributes[name]??null;}
 }
 function parse(html){
  for(const match of html.matchAll(/<([a-z]+)[^>]*\bid="([^"]+)"[^>]*>/g)){
   const element=new Element(match[2],match[1]);nodes.set(element.id,element);
   if(element.tag==='select'){const start=match.index+match[0].length; element.setOptions(html.slice(start,html.indexOf('</select>',start)));}
  }
  const group=html.match(/<div class="tabs">([\s\S]*?)<\/div>/);
  if(group)tabs=[...group[1].matchAll(/<button[^>]*>([^<]*)<\/button>/g)].map(match=>{const button=new Element('tab');button.textContent=match[1];return button;});
 }
 const app=new Element('app'),street=new Element('street');nodes.set('app',app);
 const document={querySelector:selector=>selector==='#app'?app:selector==='#street'?street:selector.startsWith('#')?nodes.get(selector.slice(1)):null,querySelectorAll:()=>[]};
 let currentHash='#segments';const location={get hash(){return currentHash;},set hash(value){currentHash=value.startsWith('#')?value:'#'+value;}};
 const liveFetch=relative=>fetch(base+relative);
 const context=vm.createContext({document,location,fetch:liveFetch,customElements:{define(name,type){components.set(name,type);}},HTMLElement:Element,console,scrollTo(){}});
 context.window=context;
 for(const file of ['reports.js','results.js','clustering-explorer.js','models.js','app.js'])vm.runInContext(fs.readFileSync(path.join(root,'gui',file),'utf8'),context,{filename:file,timeout:5000});
 const run=code=>vm.runInContext(code,context,{timeout:5000}),get=id=>{assert(nodes.has(id),'Missing control '+id);return nodes.get(id);};
 const checks=[];function check(name,fn){fn();checks.push(name);}
 function change(id,value){const control=get(id);control.value=value;control.onchange({target:control});}
 const flush=()=>new Promise(resolve=>setImmediate(resolve));
 async function explore(){run('algorithm=1;segments()');await run('clusterExplorerRequest');await flush();}
 check('Only the three original clustering tabs are visible',()=>assert.deepEqual(tabs.map(tab=>tab.textContent),['Comparison','K-Means & GMM','Hierarchical']));
 check('Original comparison stays descriptive and preserves all three families',()=>{assert.match(get('compare').innerHTML,/Neither view is an independent test/);for(const label of ['K-Means','GMM','Hierarchical'])assert(get('compare').innerHTML.includes(label));});
 change('scope','reused_validation');
 check('Comparison population selector still switches to reused validation',()=>assert.match(get('compare').innerHTML,/These 9,499 bookings informed model selection/));
 check('Comparison native settings are readable rather than internal run identifiers',()=>{assert(!get('compare').innerHTML.includes('kmeans-compact'));assert.match(get('compare').innerHTML,/Diagonal covariance/);});
 run('algorithm=2;segments()');
 check('Hierarchy retains its profiles, dendrograms and four figures',()=>{assert.match(app.innerHTML,/Ward linkage with four groups/);assert.equal((app.innerHTML.match(/data-src=/g)||[]).length,4);});
 await explore();
 check('K-Means page has the three requested sections and nine original figures',()=>{assert.match(get('cluster-explorer').innerHTML,/Explore the clusters/);assert.match(get('cluster-configuration').innerHTML,/Final model configuration/);assert.match(app.innerHTML,/Visualizations and evaluation/);assert.equal((app.innerHTML.match(/data-src=/g)||[]).length,9);});
 check('K-Means headline uses four clusters, five inputs and full-cohort 0.209',()=>{const html=get('cluster-headlines').innerHTML;for(const text of ['<strong>4</strong>','<strong>5</strong>','0.209'])assert(html.includes(text));assert.match(get('cluster-explorer').innerHTML,/not independent test results/);});
 check('External dashboard and verification links are absent from the active page',()=>assert(!/href="[^"]*(index\.html|code_walkthrough|verification|final_investigation)/.test(app.innerHTML+get('cluster-explorer').innerHTML+get('cluster-configuration').innerHTML)));
 const data=await (await fetch(base+'/api/clustering/explorer')).json();
 function synchronized(cluster){
  assert.equal(get('cluster-select').value,String(cluster.cluster));
  assert(get('cluster-profile').innerHTML.includes(cluster.name));
  assert(get('cluster-profile').innerHTML.includes(cluster.bookings.toLocaleString('en-US')));
  assert.equal(get('cluster-profile').style.values['--cluster-color'],cluster.color);
  for(const button of app.querySelectorAll('[data-cluster]'))assert.equal(button.getAttribute('aria-pressed'),String(button.dataset.cluster===String(cluster.cluster)));
 }
 for(const algorithm of ['kmeans','gmm']){
  change('cluster-algorithm',algorithm);const model=data.models[algorithm];
  check(algorithm+': dropdown options and both selection controls match the model',()=>{assert.equal(get('cluster-select').options.length,model.clusters.length);assert.equal(get('cluster-distribution').clusterButtons.length,model.clusters.length);assert.equal(get('cluster-legend').clusterButtons.length,model.clusters.length);});
  for(const [control,label] of [['cluster-distribution','stacked bar'],['cluster-legend','legend']]){
   for(const cluster of model.clusters){get(control).clusterButtons.find(button=>+button.dataset.cluster===cluster.cluster).onclick();synchronized(cluster);}
   check(algorithm+': every '+label+' segment synchronizes profile, colour and dropdown',()=>{});
  }
  for(const cluster of model.clusters){change('cluster-select',cluster.cluster);synchronized(cluster);}
  check(algorithm+': every dropdown selection synchronizes both button groups',()=>{});
 }
 check('GMM headline and configuration update to two components and diagonal covariance',()=>{assert.match(get('cluster-headlines').innerHTML,/0.283/);assert.match(get('cluster-configuration').innerHTML,/Diagonal/);assert.match(get('cluster-configuration').innerHTML,/>0.005</);assert.equal(data.models.gmm.input_count,2);});
 check('GMM near-arrival profile shows its recorded cancellation rate and count',()=>{assert.match(get('cluster-profile').innerHTML,/18.66%/);assert.match(get('cluster-profile').innerHTML,/18,761/);});
 const galleryBefore=(app.innerHTML.match(/data-src="[^"]+"/g)||[]).join('|');
 change('cluster-algorithm','kmeans');
 check('Switching back restores K-Means settings and both 0.65 weights',()=>{assert.match(get('cluster-configuration').innerHTML,/K-Means\+\+/);assert.equal((get('cluster-configuration').innerHTML.match(/>0.65</g)||[]).length,2);assert.match(get('cluster-profile').innerHTML,/23.82%/);});
 check('Algorithm changes leave all nine figure choices untouched',()=>assert.equal((app.innerHTML.match(/data-src="[^"]+"/g)||[]).join('|'),galleryBefore));
 check('Outcome description is clearly separated from fitting and selection',()=>assert.match(get('cluster-explorer').innerHTML,/Cancellation rates are descriptive outcomes and were not used to fit or select/));

 // Invoke the actual original web component, including every gallery choice and modal handler.
 const Chart=components.get('hotel-charts'),gallery=new Chart('gallery'),parts=new Map();
 for(const selector of ['figure','aside div','dialog','figure img','dialog img','h2','dialog b','figcaption','.zoom','.expand','.print','.close'])parts.set(selector,new Element(selector));
 const dialog=parts.get('dialog');dialog.showModal=()=>{dialog.open=true;};dialog.close=()=>{dialog.open=false;};
 const rail=parts.get('aside div');rail.append=(...items)=>{rail.items=items;};rail.scrollWidth=0;rail.clientWidth=100;
 parts.get('dialog img').parentElement={scrollTo(){}};
 gallery.querySelector=selector=>selector==='figure'&&!gallery.html?null:parts.get(selector);
 gallery.children=Array.from({length:9},(_,i)=>{const choice=new Element('figure-choice'),label=new Element('label');label.textContent='Figure '+(i+1);choice.querySelector=()=>label;choice.dataset={src:'recorded-figure-'+i+'.png',note:'Recorded caption '+i};return choice;});
 const choices=gallery.children;gallery.connectedCallback();
 for(const choice of choices){choice.onclick();assert.equal(parts.get('figure img').src,choice.dataset.src);}
 check('All nine original figure choices execute the unchanged viewer handler',()=>assert.equal(rail.items.length,9));
 parts.get('.expand').onclick();
 check('Expand opens the original figure and modal',()=>{assert.equal(dialog.open,true);assert.equal(parts.get('dialog img').src,parts.get('figure img').src);});
 parts.get('.zoom').onclick();
 check('Zoom toggles magnification and its accessible label',()=>{assert(dialog.classList.contains('magnified'));assert.equal(parts.get('.zoom').textContent,'Fit chart');});
 parts.get('dialog img').onclick();parts.get('.close').onclick();
 check('Image zoom toggle and Close restore the viewer state',()=>{assert(!dialog.classList.contains('magnified'));assert.equal(dialog.open,false);});

 run('algorithm=1;segments()');app.innerHTML='Another page';await flush();
 check('Late profile responses cannot overwrite a different page',()=>assert.equal(app.innerHTML,'Another page'));
 context.location.hash='#models';run('route()');
 check('Existing classification report still renders saved comparisons',()=>{assert.match(app.innerHTML,/Random Forest/);assert.match(get('matrix').innerHTML,/Correct cancellation/);});
 tabs[1].onclick();
 check('Existing regression report still renders saved comparisons',()=>{assert.match(app.innerHTML,/Nightly rate/);assert.match(app.innerHTML,/Ridge/);});
 context.location.hash='#tuning';run('route()');change('search','K-Means');
 check('Original Tuning tables remain and have no removed-tab shortcut',()=>{assert.match(get('trials').innerHTML,/selected settings/);assert(!get('trials').innerHTML.includes('open-clustering-evidence'));});
 run('clusterExplorerRequest=null');context.fetch=async()=>({ok:false});run('algorithm=1;segments()');await run('clusterExplorer()');
 check('A failed profile request exposes an alert and Retry',()=>{assert.match(get('cluster-explorer').innerHTML,/role="alert"/);assert.equal(typeof get('retry-clusters').onclick,'function');});
 context.fetch=liveFetch;await get('retry-clusters').onclick();
 check('Retry restores the saved final-model explorer',()=>assert.match(get('cluster-explorer').innerHTML,/Booking distribution/));
 const result={method:'Actual application scripts, live read-only API and DOM test double',real_browser:false,passed:checks.length,checks};
 if(reportFolder){fs.mkdirSync(reportFolder,{recursive:true});fs.writeFileSync(path.join(reportFolder,'control_checks.json'),JSON.stringify(result,null,2)+'\n');}
 return result;
}
module.exports=verify;
if(require.main===module)verify().then(result=>console.log(JSON.stringify(result,null,2))).catch(error=>{console.error(error);process.exitCode=1;});
