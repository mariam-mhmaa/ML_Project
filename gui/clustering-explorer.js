// Read-only final-model presentation. The figure viewer remains independent.
let clusterExplorerRequest=null

function loadClusterExplorer(){
 if(!clusterExplorerRequest){
  clusterExplorerRequest=fetch('/api/clustering/explorer').then(response=>{
   if(!response.ok)throw Error('The saved cluster profiles could not be loaded.')
   return response.json()
  }).catch(error=>{clusterExplorerRequest=null;throw error})
 }
 return clusterExplorerRequest
}

async function clusterExplorer(){
 const root=app.querySelector('#cluster-explorer'),configuration=app.querySelector('#cluster-configuration')
 root.innerHTML='<h2>Explore the clusters</h2><p role="status">Loading saved cluster profiles…</p>'
 try{
  const data=await loadClusterExplorer()
  if(!root.isConnected||!configuration.isConnected)return
  renderClusterExplorer(root,configuration,data)
 }catch(error){
  if(!root.isConnected)return
  root.innerHTML='<h2>Explore the clusters</h2><p role="alert">'+safe(error.message)+'</p><button id="retry-clusters">Retry</button>'
  root.querySelector('#retry-clusters').onclick=clusterExplorer
 }
}

function renderClusterExplorer(root,configuration,data){
 root.innerHTML=`<h2>Explore the clusters</h2>
  <label class="cluster-picker" for="cluster-algorithm">Algorithm <select id="cluster-algorithm"><option value="kmeans">K-Means</option><option value="gmm">GMM</option></select></label>
  <div class="cluster-headlines" id="cluster-headlines"></div>
  <p class="cluster-scope">Descriptive full-cohort behavioural evaluation · ${fmt(data.bookings)} bookings. Silhouette uses the recorded ${fmt(data.silhouette_panel_rows)}-booking panel. These scores are not independent test results.</p>
  <h3>Booking distribution</h3><div class="cluster-distribution" id="cluster-distribution" role="group" aria-label="Cluster booking shares"></div>
  <div class="cluster-legend" id="cluster-legend" role="group" aria-label="Select a cluster by name"></div>
  <label class="cluster-picker" for="cluster-select">Selected cluster <select id="cluster-select"></select></label>
  <article class="panel cluster-profile" id="cluster-profile" aria-live="polite"></article>
  <p class="cluster-note">Cancellation rates are descriptive outcomes and were not used to fit or select the clustering models.</p>`
 const find=selector=>root.querySelector(selector)
 let activeModel=data.models.kmeans
 function selectCluster(id){
  const cluster=activeModel.clusters.find(item=>item.cluster===Number(id))
  find('#cluster-select').value=String(cluster.cluster)
  root.querySelectorAll('[data-cluster]').forEach(button=>button.setAttribute('aria-pressed',String(Number(button.dataset.cluster)===cluster.cluster)))
  const percent=value=>fixed(100*value,2)+'%'
  find('#cluster-profile').style.setProperty('--cluster-color',cluster.color)
  find('#cluster-profile').innerHTML=`<h3>${safe(cluster.name)}</h3><p>${fmt(cluster.bookings)} bookings · ${percent(cluster.share)} of the cohort</p>
   <dl class="cluster-profile-values">
    <div><dt>Median lead time</dt><dd>${fixed(cluster.median_lead_time,0)} <small>days</small></dd></div>
    <div><dt>Median stay length</dt><dd>${fixed(cluster.median_nights,0)} <small>nights</small></dd></div>
    <div><dt>Average guests</dt><dd>${fixed(cluster.mean_guests,2)}</dd></div>
    <div><dt>Average special requests</dt><dd>${fixed(cluster.mean_requests,2)}</dd></div>
    <div><dt>Historical cancellation rate</dt><dd>${percent(cluster.cancellation_rate)}</dd></div>
    <div><dt>Bookings</dt><dd>${fmt(cluster.bookings)}</dd></div>
   </dl>`
 }
 function showModel(){
  const algorithm=find('#cluster-algorithm').value
  activeModel=data.models[algorithm]
  find('#cluster-headlines').innerHTML=[
   [algorithm==='gmm'?'Components':'Clusters',activeModel.cluster_count],
   ['Selected input features',activeModel.input_count],
   ['Full-cohort behavioural Silhouette',fixed(activeModel.silhouette,3)]
  ].map(([label,value])=>'<div class="panel"><small>'+label+'</small><strong>'+value+'</strong></div>').join('')
  find('#cluster-distribution').innerHTML=activeModel.clusters.map(cluster=>
   `<button type="button" data-cluster="${cluster.cluster}" style="--cluster-color:${cluster.color};flex-grow:${cluster.share}" aria-label="${safe(cluster.name)}: ${fixed(100*cluster.share,2)} percent, ${fmt(cluster.bookings)} bookings" aria-pressed="false"><span>${fixed(100*cluster.share,2)}%</span></button>`).join('')
  find('#cluster-legend').innerHTML=activeModel.clusters.map(cluster=>
   `<button type="button" data-cluster="${cluster.cluster}" aria-pressed="false"><span class="cluster-swatch" style="background:${cluster.color}" aria-hidden="true"></span><span>${safe(cluster.name)}<small>${fmt(cluster.bookings)} bookings</small></span></button>`).join('')
  find('#cluster-select').innerHTML=activeModel.clusters.map(cluster=>'<option value="'+cluster.cluster+'">'+safe(cluster.name)+'</option>').join('')
  root.querySelectorAll('[data-cluster]').forEach(button=>button.onclick=()=>selectCluster(button.dataset.cluster))
  configuration.innerHTML='<h2>Final model configuration</h2>'+table(['Parameter','Value'],activeModel.parameters.map(row=>[row.name,safe(row.value)]))+
   '<h3>Selected features</h3><ul class="cluster-features">'+activeModel.features.map(feature=>'<li>'+safe(feature.name)+'</li>').join('')+'</ul>'+
   '<details><summary>Transformations and feature weights</summary>'+table(['Selected feature','Transformation','Weight'],activeModel.features.map(feature=>[feature.name,feature.transformation,fixed(feature.weight,2)]))+
   '<p>Each coordinate is scaled by the square root of its feature weight.'+(algorithm==='kmeans'?' Missing child counts use the fitting-data median before calculating total guests.':'')+'</p></details>'+
   '<p class="cluster-note">Neither final model uses PCA for fitting. PCA is used for visualization where applicable.</p>'
  selectCluster(activeModel.clusters[0].cluster)
 }
 find('#cluster-algorithm').onchange=showModel
 find('#cluster-select').onchange=event=>selectCluster(event.target.value)
 showModel()
}
