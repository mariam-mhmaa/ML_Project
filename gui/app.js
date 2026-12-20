const street=document.querySelector('#street')
const app=document.querySelector('#app')
// --- Format counts and percentages ---
//We format large counts with commas and turn fractions into percentages for display
const fmt=n=>n.toLocaleString('en-US'), percent=n=>(100*n).toFixed(1)+'%'
const icons=[
'<rect x="6" y="15" width="44" height="32" rx="6"/><path d="M22 15V9h12v6M16 15v32M40 15v32M11 47v3M45 47v3"/>',
'<rect x="6" y="11" width="44" height="38" rx="5"/><path d="M6 22h44M17 6v10M39 6v10M22 29l12 12m0-12L22 41"/>',
'<path d="M6 28L29 5h20v20L26 48z"/><circle cx="41" cy="13" r="3"/><text x="17" y="34" stroke="none" fill="currentColor" font-size="20">€</text>',
'<path d="M4 44V15m0 15h48v14M4 39h48M9 30v-9h12v9m4 0V19h20q7 0 7 11"/>']
const date=k=>new Date(k+'-01T12:00').toLocaleDateString('en-US',{month:'short',year:'numeric'})
// --- Calculate the booking summary ---
//We use the totals for the selected months to calculate the averages and cancellation rate
const summary=r=>[fmt(r[0]),percent(r[1]/r[0]),'€'+(r[2]/100/r[0]).toFixed(2),(r[3]/r[0]).toFixed(2)]
const fields=['Bookings','Cancellation rate','Average daily rate','Nights per stay']
let year='',metric=0,cut=0,task=0
// --- Prepare the data for the chosen year ---
function data(page){
 //We only keep the months that match the year the user picked
 const rows=Object.entries(months).filter(([k])=>k.startsWith(year))
 const totals=rows.reduce((a,[,r])=>r.map((v,i)=>v+a[i]),[0,0,0,0])
 const picker='<select aria-label="Arrival year">'+['','2015','2016','2017'].map(y=>`<option value="${y}" ${year===y?'selected':''}>${y||'All years'}</option>`).join('')+'</select>'
 const cards=summary(totals).map((v,i)=>`<div class="stat"><svg viewBox="0 0 56 56" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round">${icons[i]}</svg><div>${fields[i]}<strong>${v}</strong></div></div>`).join('')
 const values=rows.map(([,r])=>[r[0],100*r[1]/r[0],r[2]/100/r[0],r[3]/r[0]][metric])
 const ceiling=Math.ceil(Math.max(...values)/4)*4
 const chart=`<div class="panel"><div class="row"><h2>Monthly trends</h2><select id="metric" aria-label="Trend metric">${fields.map((f,i)=>`<option value="${i}" ${metric===i?'selected':''}>${f}</option>`).join('')}</select></div>
 <div class="plot">${[0,1,2,3,4].map(i=>`<div class="line" style="bottom:${i*25}%"><span>${fmt(i*ceiling/4)}</span></div>`).join('')}
 ${rows.map(([k,r],i)=>`<button class="bar" style="height:${100*values[i]/ceiling}%" data-hint="${date(k)} · ${summary(r)[metric]}" aria-label="${date(k)} · ${summary(r)[metric]}"></button>`).join('')}</div>
 <div class="axis">${rows.map(([k],i)=>i%(year?3:6)===0?`<span style="left:${(i+.5)*100/rows.length}%">${date(k)}</span>`:'').join('')}</div></div>
 `
 //The overview and data page use the same monthly numbers
 if(page==='overview'){
  overview({rows,totals,picker,cards,chart})
  app.querySelector('select').onchange=e=>{year=e.target.value;data(page)}
  document.querySelector('#metric').onchange=e=>{metric=+e.target.value;data(page)}
  return
 }
 app.innerHTML=`<small>01 / Raw data · H2.csv</small><h1>Booking register</h1><p>31 original fields, summarized by scheduled arrival month. Includes canceled stays.</p>
 ${analysisFigures()}<div class="row heading"><h2>Monthly records</h2>${picker}</div>${table(['Arrival',...fields],rows.map(([k,r])=>[date(k),...summary(r)]))}`
 app.querySelector('select').onchange=e=>{year=e.target.value;data(page)}

}
// --- Build a results table ---
//We reuse this function to make tables from column headings and rows
function table(headers,rows){
 return '<div class="panel scroll"><table><thead><tr>'+headers.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'
}
// --- Switch between tabs ---
//Each tab passes its position to update so we can show the section we clicked
function tabs(names,index,update){
 app.insertAdjacentHTML('beforeend','<div class="tabs">'+names.map((n,i)=>`<button aria-pressed="${i===index}">${n}</button>`).join('')+'</div>')
 app.querySelectorAll('.tabs button').forEach((b,i)=>b.onclick=()=>update(i))
}
// --- Choose which page to show ---
function route(){
 //The part after # tells us which page to show, e.g. #booking opens the form
 let page=location.hash.slice(1)||'overview'
 if(!['overview','models','segments','data','booking','tuning'].includes(page))page='overview'
 street.hidden=page!=='overview'
 document.querySelectorAll('nav a').forEach(a=>a.classList.toggle('active',a.hash==='#'+page))
 app.className='wrap sheet'
 //We call the function that draws the selected page inside the same app area
 if(page==='models')models()
 else if(page==='segments')segments()
 else if(page==='booking') bookingPage()
 else if(page==='tuning') tuning()
 else data(page)
 if(street && location.hash==='#trends')document.querySelector('#trends').scrollIntoView()
 else window.scrollTo(0,0)
}
//Changing the link runs route again so the back button also works
window.onhashchange=route
route()
