const timeButton=document.querySelector('#time')
const scene=document.querySelector('.panorama')
scene.setAttribute('viewBox','0 85 1440 695')
scene.setAttribute('aria-label','City Hotel with a passing tram and three clickable storefronts')
// --- Choose the colours for each time of day ---
// Keep the same tram running when the sky changes. Only swap paint values.
//We keep the colour choices together so we can switch the whole scene between day and night
const palette={
 '#15253e':'#b1d2e9','#416489':'#d2e2ec','#bc9190':'#ebebdd','#f7bd89':'#fff6dc',
 '#122138':'#e7f0f5','#162741':'#d2e2ec','#344966':'#87a8bf','#546384':'#adc6d5',
 '#182039':'#688199','#36526c':'#ebcdb7','#27394e':'#aa8978',
 '#875860':'#b3c9d5','#5d414f':'#79a3c3','#956769':'#99b8cd','#584054':'#66869c',
 '#ab7263':'#f1d2b6','#57394a':'#ba8f7a','#c78465':'#f9e5cf','#704455':'#d6aa8b',
 '#ad6b58':'#ebcdb7','#ebac7f':'#957662','#ffd391':'#fff7ec',
 '#17283d':'#536c81','#172c45':'#63493c','#41617f':'#79a3c3','#462d37':'#81574a',
 '#ec9060':'#a3c4db','#ffdfa2':'#fff4de','#502f37':'#3a2119','#17253c':'#3a2119',
 '#ffe3b3':'#fff5e7','#ffe3a0':'#fff5e7','#142136':'#ad9586','#21354d':'#8a9ba4','#0d182a':'#6d818d',
 '#17283a':'#537989','#101c2d':'#425163','#121d30':'#49372f',
 '#803e37':'#a64e39','#f4c890':'#ffecd3','#453744':'#47372f'
}
//We keep track of which parts of the drawing need a colour change
const changes=[]
scene.querySelectorAll('*').forEach(element=>{
 for(const name of ['fill','stroke','stop-color']){
  const value=element.getAttribute(name)
  if(palette[value])changes.push([element,name,value,palette[value]])
 }
})
scene.querySelector('.spark').previousElementSibling.insertAdjacentHTML('afterend',`
<g class="sunrise"><circle cx="756" cy="225" r="67" fill="#fff1c7"/>
<g fill="#fffaf0" opacity=".89"><path d="M530 299q18-23 60-20q46-66 98-9q46-16 82 29Z"/>
<path d="M1079 261q26-30 64-23q50-70 125-8q40-5 76 31Z"/></g>
<path d="M535 184q15-1 23 12q7-17 24-19M596 150q9-1 17 7q6-12 17-12" stroke="#536c81" fill="none" stroke-width="3"/></g>`)
// --- Switch between day and night ---
//We change the lighting on the drawing when the user clicks the time button
function lighting(night){
 streetElement.classList.toggle('evening',night)
 for(const [el,key,dusk,day] of changes)el.setAttribute(key,night?dusk:day)
 timeButton.setAttribute('aria-pressed',String(night))
 timeButton.querySelector('span').textContent=night?'Daylight':'Dusk'
}
const streetElement=document.querySelector('#street')
timeButton.onclick=()=>lighting(!streetElement.classList.contains('evening'))
lighting(false)

// --- Show the hotel overview ---
//We use the totals and charts prepared in app.js for the overview
function overview({rows,totals,picker,cards,chart}){
 app.className='wrap dashboard'
 app.innerHTML=`<div class="row heading"><h2 id="trends">At a glance</h2><div class="period">${date(rows[0][0])} — ${date(rows.at(-1)[0])} ${picker}</div></div>
 <section class="stats">${cards}</section>
 <section class="charts">${chart}
 <div class="panel"><h2>Booking status</h2><div class="ring" style="--part:${percent(totals[1]/totals[0])}"><strong>${fmt(totals[0])}</strong>bookings</div>
 <div class="legend">Kept <b>${fmt(totals[0]-totals[1])}</b></div><div class="legend">Canceled <b>${fmt(totals[1])}</b></div></div></section>`
}
