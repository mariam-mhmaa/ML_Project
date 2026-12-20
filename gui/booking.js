/* The form submits one booking only. No target fields or browser storage. */
// --- Group the booking fields ---
//We group the inputs into sections and keep an example value for each field
const groups=[
 ['Arrival & stay',[
 ['Arrival','Arrival date','2017-07-15'],['LeadTime','Lead time (days)',30],
 ['StaysInWeekNights','Week nights',3],['StaysInWeekendNights','Weekend nights',2],
 ['ReservedRoomType','Reserved room','A'],['Meal','Meal plan','BB']]],
 ['Guests & requests',[
 ['Adults','Adults',2],['Children','Children',0],['Babies','Babies',0],
 ['Country','Country code','PRT'],['RequiredCarParkingSpaces','Parking spaces',0],['TotalOfSpecialRequests','Special requests',1]]],
 ['Booking history & source',[
 ['IsRepeatedGuest','Returning guest','0'],['PreviousCancellations','Previous cancellations',0],
 ['PreviousBookingsNotCanceled','Prior non-canceled bookings',0],['CustomerType','Customer type','Transient'],
 ['MarketSegment','Market segment','Online TA'],['DistributionChannel','Booking channel','TA/TO']]],
 ['Optional details',[
 ['Agent','Agency ID',''],['Company','Company ID',''],['ArrivalDateWeekNumber','Week number','']]]
]
// --- Build one input or dropdown ---
//name is the key Python expects and label is what the user sees
function control([name,label]){
 const options=name==='IsRepeatedGuest'?['0','1']:reports.categories[name]
 const optional=['Agent','Company','ArrivalDateWeekNumber','Children'].includes(name)
 let input
 //We show a dropdown when the field has a list of choices
 if(options){
  const choices=options.map(v=>`<option value="${safe(v)}">${name==='IsRepeatedGuest'?(v==='1'?'Yes':'No'):safe(v)}</option>`)
  input=`<select required name="${name}"><option value="">Choose…</option>${choices.join('')}</select>`
 }else if(name==='Arrival'){
  input='<input required name="Arrival" type="date" min="2015-01-01" max="2017-12-31">'
 }else{
  const week=name==='ArrivalDateWeekNumber'
  input=`<input name="${name}" type="number" min="${week?1:0}" max="${week?53:999999}" step="1"
    ${optional?'':'required'} placeholder="${week?'Auto':name==='Children'?'Median if blank':optional?'Not applicable':'0'}">`
 }
 return `<label>${label}${input}</label>`
}
// --- Show the booking form ---
//We build the form here and wait for the server without freezing the page
async function bookingPage(){
 app.innerHTML=`<small>05 / Live predictions</small><h1>Test a booking</h1>
 <form id="bookingForm" autocomplete="off">
 <div class="form-top"><button type="button" id="example">Load example</button><button type="reset">Reset</button>
 <span id="service" role="status">Checking saved models…</span></div>
 <div class="booking-layout"><div>
 ${groups.map(([title,fields])=>`<section class="panel inputs"><h2>${title}</h2><div class="fields">${fields.map(control).join('')}</div></section>`).join('')}

 </div>
 <aside class="panel receipt"><small>City Hotel · Estimate</small>
 <section aria-live="polite" id="prediction"></section>
 <p id="problem" role="alert"></p>
 <button type="submit" class="primary" disabled>Predict booking →</button>
 <details open><summary>Selected models</summary>
 <p>ADR · Tuned Random Forest<br>Lowest CV RMSE · ${money(reports.regression[0].rmse)}</p>
 <p>Cancellation · Tuned Random Forest<br>Highest CV F1 · ${percent(reports.classification[0].val_f1_mean)}</p>
 <a href="#models">Compare models ↗</a></details>
 </aside></div></form>`
 const form=app.querySelector('form')
 const status=form.querySelector('#service'),problem=form.querySelector('#problem')
 const submit=form.querySelector('[type=submit]'),result=form.querySelector('#prediction')
 // --- Clear an old prediction ---
 //We count edits so an old prediction cannot appear beside a new booking
 let revision=0
 function clear(){
  revision++
  result.innerHTML='<p>Minimum of 1 guest and 1 night.</p>'
  problem.textContent=''
 }
 clear()
 //We clear the previous result when a field changes
 form.oninput=clear
 form.onreset=clear
 // --- Fill in the example booking ---
 //Load example fills the form so the TA can try one booking without a CSV
 form.querySelector('#example').onclick=()=>{
  clear()
  for(const [,fields] of groups)for(const [name,,value] of fields)form.elements.namedItem(name).value=value
 }
 // --- Send the booking to Python ---
 form.onsubmit=async e=>{
  //We stop the usual form submission from reloading the page
  e.preventDefault()
  clear()
  const id=revision
  submit.disabled=true
  if(window.innerWidth<=800)result.parentElement.scrollIntoView({block:'nearest'})
  result.textContent='Running both pipelines…'
  try{
   //FormData collects the inputs and JSON.stringify turns them into text we can send to Python
   const body=JSON.stringify(Object.fromEntries(new FormData(form)))
   //This POST request goes to predict in main.py
   const response=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body})
   // --- Read the prediction and check for edits ---
   //We read the reply as an object so we can use answer.adr and answer.probability
   const answer=await response.json()
   //Ignore this reply if the user has already changed the form
   if(id!==revision)return
   if(!response.ok)throw Error(typeof answer.detail==='string'?answer.detail:'Please check the booking fields.')
   result.innerHTML=`<p>Average daily rate</p><strong>${money(answer.adr)}</strong><p>Predicted outcome</p>
    <h2>${answer.canceled?'Canceled':'Not canceled'}</h2>
    <meter aria-label="Cancellation probability" max="1" value="${answer.probability}"></meter>
    <p>${percent(answer.probability)} estimated cancellation probability</p>`
   if(answer.membership)result.insertAdjacentHTML('beforeend',
    `<details><summary>Booking segments</summary><p>K-Means ${answer.kmeans} &middot; ${['Longer stays with requests','Larger parties','Short-notice short stays','Advance bookings with few requests'][answer.kmeans]}</p>
    <p>GMM ${answer.gmm} &middot; ${answer.gmm?'Near-arrival bookings':'Advance arrivals'}</p>
    <p>GMM membership by group</p>${answer.membership.map((v,i)=>'<p>'+i+' &middot; '+percent(v)+'</p>').join('')}
    <p>Group IDs differ by model.</p><a href="#segments">Explore profiles</a></details>`)
  }catch(error){
   if(id===revision){result.textContent='No prediction';problem.textContent=error.message}
  }finally{submit.disabled=false}
 }
 // --- Check the connection to the models ---
 //Opening the HTML file alone skips the Python server needed for predictions
 if(location.protocol==='file:'){
  status.innerHTML='For predictions, start <b>Launch Hotel.cmd</b> and <a href="http://127.0.0.1:8382/#booking">open the local app ↗</a>.'
  return
 }
 //We check which models are loaded before letting the user predict
 try{
  const response=await fetch('/api/status',{cache:'no-store'})
  const info=await response.json()
  if(info.loaded.length!==2)throw Error()
  status.textContent='●  Models ready'
  submit.disabled=false
 }catch{
  status.textContent='Pipelines unavailable. Run prepare_gui.py and restart Launch Hotel.cmd.'
 }
}
