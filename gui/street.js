const city=document.querySelector('#city')
// --- Draw the street and tram ---
//We put the hotel and the rest of the street together in the same drawing
function streetScene(){
 const row=(n,fn)=>Array.from({length:n},(_,i)=>fn(i)).join('')
 const use=(id,x,y,s=1)=>`<use href="#${id}" transform="translate(${x} ${y}) scale(${s})"/>`
 const links=[['data','Dataset'],['models','Models'],['segments','Clustering']]
 return `<svg class="panorama" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1440 780" role="group" aria-label="City Hotel street at dusk">
 <defs>
 <linearGradient id="sky" x2="0" y2="1"><stop stop-color="#15253e"/><stop offset=".43" stop-color="#416489"/><stop offset=".68" stop-color="#bc9190"/><stop offset=".83" stop-color="#f7bd89"/></linearGradient>
 <linearGradient id="shade"><stop stop-color="#122138" stop-opacity=".84"/><stop offset=".55" stop-color="#162741" stop-opacity="0"/></linearGradient>
 <linearGradient id="road" x2="0" y2="1"><stop stop-color="#21354d"/><stop offset="1" stop-color="#0d182a"/></linearGradient>
 <linearGradient id="lit" x2="0" y2="1"><stop stop-color="#ec9060"/><stop offset="1" stop-color="#ffdfa2"/></linearGradient>
 <radialGradient id="haze"><stop stop-color="#fff2b4" stop-opacity=".55"/><stop offset="1" stop-color="#ffba78" stop-opacity="0"/></radialGradient>
 <g id="light"><path d="M0 0V155m-10 0h20M-13 0h26L0-17Z" stroke="#121d30" stroke-width="6"/><path fill="#ffe5ac" stroke="#121d30" stroke-width="3" d="M-14 0h28L9 29H-9Z"/><circle cy="13" r="75" fill="url(#haze)"/></g>
 <g id="tree"><path fill="#17283a" d="M-42 2Q-77-24-49-52Q-70-81-29-91Q-17-131 11-106Q51-105 44-68Q82-44 47-16Q59 13 17 8Z"/><path stroke="#101c2d" stroke-width="6" fill="none" d="M0 80v-151M0-9l-34-29M0-33l22-22"/></g>
 </defs>
 <path fill="url(#sky)" d="M0 0H1440V680H0Z"/>
 ${row(100,i=>`<circle class="spark" style="animation-delay:-${i%8}s" cx="${i*113%1440}" cy="${i*i*17%430}" r="${i%4*.36+.5}" fill="#fff6cf"/>`)}
 <circle cx="755" cy="201" r="139" fill="url(#haze)" opacity=".55"/><path d="M769 151a49 49 0 1 0 34 77a53 53 0 0 1-34-77" fill="#ffe3b3"/>
 ${row(2,j=>row(32,i=>`<g transform="translate(${i*49-10} ${490+j*72+i*37%120})"><path fill="${j?'#344966':'#546384'}" d="M0 0h8v-12h9V0h38v240H0Z"/>${row(12,k=>`<rect x="${k%3*13+8}" y="${Math.floor(k/3)*19+8}" width="6" height="10" fill="#ffd098" opacity="${(i+k)%4*.18}"/>`)}</g>`))}
 <rect width="1440" height="680" fill="url(#shade)"/>
 <path stroke="#182039" fill="none" stroke-width="2" d="M0 443Q285 615 682 519T1440 455M0 514Q401 605 706 528T1440 519"/>
 ${hotel()}
 ${links.map(([page,label],i)=>`<a class="sign" href="#${page}" aria-label="Explore ${label}"><g transform="translate(${802+i*185} 531)"><rect x="-7" y="-94" width="181" height="222" fill="transparent" pointer-events="all"/><rect width="167" height="45" rx="4" fill="#17253c" stroke="#ffc685" stroke-width="2"/><text x="84" y="30" font-family="Georgia" font-size="22" text-anchor="middle" fill="#ffe3b3">${label} ↗</text></g></a>`).join('')}
 <path fill="#142136" d="M0 670H1440v110H0Z"/>
 <path d="M0 691H1440V780H0Z" fill="url(#road)"/>
 ${row(240,i=>`<rect x="${(i*127)%1440}" y="${696+i*19%82}" width="${i%26+5}" height="2" fill="${i%3?'#ffb675':'#79a3c3'}" opacity="${(i%7)*.055}"/>`)}
 <path stroke="#98a6b1" opacity=".65" stroke-width="3" d="M0 686H1440M0 725H1440M0 743H1440"/>
 ${use('tree',42,591,1.05)}${use('tree',169,630,.57)}${use('light',725,520)}${use('light',1390,520)}${use('light',69,521)}
 <g class="tram" pointer-events="none">
 <path d="M110 603l-50-32 72-31 46 29-68 34Z" fill="none" stroke="#1b2132" stroke-width="4"/>
 <rect x="9" y="599" width="276" height="119" rx="18" fill="#803e37" stroke="#151e2d" stroke-width="5"/>
 <path fill="#f4c890" d="M10 611h273v60H10Z"/><path stroke="#ffcd8c" stroke-width="4" d="M10 679h270"/>
 ${row(8,i=>`<rect x="${18+i*33}" y="619" width="26" height="42" rx="4" fill="url(#lit)" stroke="#483138" stroke-width="4"/><path fill="#453744" d="M${19+i*33} 659q12-25 24 0"/><circle cx="${31+i*33}" cy="643" r="6" fill="#453744"/>`)}
 <rect x="111" y="591" width="66" height="21" rx="3" fill="#162639"/><text x="144" y="606" text-anchor="middle" fill="#ffc990" font-family="Georgia">H2</text>
 <path stroke="#101a28" stroke-width="12" d="M9 717H284"/>
 <circle cx="264" cy="695" r="8" fill="#fff1b7"/><circle cx="264" cy="695" r="50" fill="url(#haze)"/>
 ${row(4,i=>`<circle cx="${[40,73,220,253][i]}" cy="720" r="11" fill="#101a28"/>`)}
 </g>
 </svg>`
}
city.innerHTML=streetScene()+'<div class="rain"></div>'
// --- Turn the rain on or off ---
//The weather button switches the rain effect on and off
const weather=document.querySelector('#weather')
weather.onclick=()=>{
 const on=city.classList.toggle('wet')
 weather.setAttribute('aria-pressed',String(on))
 weather.querySelector('span').textContent=on?'Clear skies':'Make it rain'
}
