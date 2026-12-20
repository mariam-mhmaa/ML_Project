/* A small architectural illustration composed from repeating bays. */
// --- Draw the hotel and repeat the windows ---
//We draw the hotel with SVG shapes and reuse the same pieces for repeated windows and floors
function hotel(){
 const repeat=(n,fn)=>Array.from({length:n},(_,i)=>fn(i)).join('')
 const use=(id,x,y,s=1)=>'<use href="#'+id+'" transform="translate('+x+' '+y+') scale('+s+')"/>'
 const roof=(x,y,w,n)=>`<g transform="translate(${x} ${y})">
 <path fill="#957662" d="M19 -48v-34h16v34m${w-74} 0v-34h16v34"/>
 <path fill="#46637a" d="M-4 0L9-68H${w-9}L${w+4} 0Z"/>
 ${repeat(n*6,i=>`<path stroke="#79a3c3" stroke-width=".7" d="M${12+i*(w-20)/(n*6)}-65l-3 65"/>`)}
 <path fill="#ebcdb7" d="M6-69h${w-12}v5H6z"/>
 ${repeat(n,i=>use("dormer",w*(i+.5)/n,0))}
 <rect width="${w+10}" x="-5" height="8" fill="#fff6e6"/></g>`
 const wing=(x,y,w,n)=>`<g transform="translate(${x} ${y})">
 <rect width="${w}" height="305" fill="#f4dfcb"/>
 ${repeat(29,i=>`<path d="M0 ${i*10}h${w}" stroke="#c69e86" stroke-width=".65"/>`)}
 ${repeat(3,j=>`<rect y="${j*70+9}" width="${w}" height="5" fill="#be9781" stroke="none"/>
 ${repeat(n,i=>use("bay",w*(i+.5)/n,19+j*70))}`)}
 ${repeat(n,i=>use("shop",w*(i+.5)/n,228))}
 ${roof(0,0,w,n)}</g>`
 const tree=(x,y,s)=>`<g transform="translate(${x} ${y}) scale(${s})">
 ${repeat(22,i=>`<circle cx="${Math.sin(i*8)*35}" cy="${-i*4}" r="${22+i%8}" fill="${['#597c91','#7499a9','#46637a'][i%3]}" stroke="none"/>`)}
 <path fill="#3a2119" d="M-4 92L-2-4l-25-31 25 22L0-78 3-29l23-26L4-20 6 92Z"/></g>`
 return `<svg class="grand" x="525" y="118" width="960" height="552" viewBox="0 0 800 460" preserveAspectRatio="xMaxYMax meet" xmlns="http://www.w3.org/2000/svg" aria-hidden="true" stroke="#573b30" stroke-width="1.4" stroke-linejoin="round">
 <defs>
 <g id="dormer"><path fill="#ffeedc" d="M-15 0v-34q15-24 30 0V0z"/><path fill="#6991ae" d="M-9 0v-31q9-15 18 0V0z"/><path stroke="#fff5df" d="M0-35V0M-9-21H9"/><path d="M-19-32Q0-60 19-32" fill="none" stroke-width="3"/></g>
 <g id="bay">
 <path fill="#bc9177" stroke="none" d="M-17 0h38v53h-38z"/>
 <path fill="#fff6e6" d="M-17 0h34v52h-34z"/><path fill="#46637a" d="M-12 5h24v43h-24z"/>
 <path fill="#79a3c3" stroke="none" d="M-11 6H11L-11 41Z"/>
 <path d="M0 5v44M-12 19H12" stroke="#fff6e6" stroke-width="2.6"/>
 <path fill="#fff6e6" d="M-21-3h42v5h-42zM-23 49h46v4h-46z"/>
 <path d="M-22 34h44v15h-44Z" fill="none" stroke-width="2"/>
 ${repeat(9,i=>`<path d="M${i*5-20} 34v15" />`)}
 </g>
 <g id="awning">${repeat(10,i=>`<path transform="translate(${i*6-30} 0)" fill="${i%2?'#fff6e6':'#79a3c3'}" stroke-width=".7" d="M0 0h6v16q-3 6-6 0z"/>`)}</g>
 <g id="shop"><path d="M-21 86V14a21 21 0 0 1 42 0V86" fill="#46637a"/><path stroke="#ebcdb7" d="M0 0v80M-21 33h42"/>${use('awning',0,3)}</g>
 </defs>
 ${wing(153,185,244,4)}${wing(517,185,244,4)}
 <path d="M453 100V12" stroke-width="3"/><path class="flag" d="M453 16q24-14 54 1v27q-26-14-54-1z" fill="#79a3c3"/>
 <path d="M357 145Q370 46 453 60Q536 46 549 145" fill="#46637a"/>
 <path d="M397 145Q400 60 453 60Q506 60 509 145M453 60v69" fill="none" stroke="#79a3c3" stroke-width="3"/>
 <rect x="434" y="51" width="38" height="10" fill="#ebcdb7"/>
 <path d="M355 460V146L453 106L551 146V460Z" fill="#ffefdb"/>
 <path d="M343 149l110-49 110 49v8l-110-46-110 46z" fill="#ebcdb7"/>
 <circle cx="453" cy="142" r="17" fill="#fffaf0"/><path fill="none" stroke-width="2" d="M445 136l8 6 5-10"/>
 <text x="456" y="189" text-anchor="middle" fill="#3a2119" stroke="none" style="font: bold 23px Georgia;letter-spacing:6px">HOTEL</text>
 <path d="M352 200H554M352 205H554" stroke-width="2"/>
 ${repeat(2,j=>repeat(3,i=>use('bay',391+i*62,215+j*70)))}
 ${repeat(2,i=>`<rect x="${356+i*183}" y="209" width="10" height="252" fill="#ebcdb7"/>`)}
 ${repeat(3,i=>use('shop',391+i*62,377))}
 <path d="M385 459v-88h136v88" fill="#3a2119"/>
 <path d="M409 460v-80h88v80M453 380v80M444 424v13M462 424v13" stroke="#ebcdb7" stroke-width="3" fill="none"/>
 <path d="M390 341h126l24 30H366z" fill="#79a3c3"/>
 <rect x="366" y="371" width="174" height="19" fill="#46637a"/>
 <text x="453" y="385" text-anchor="middle" stroke="none" fill="#fff6e6" font-size="13">★　★　★　★　★</text>
 ${tree(185,400,1.03)}${tree(755,362,1.35)}${tree(84,436,.68)}${tree(655,443,.63)}
 ${repeat(2,i=>`<g transform="translate(${355+i*196} 403)"><ellipse ry="24" rx="15" fill="#597c91"/><path fill="#957662" d="M-14 17h28l-4 33h-20z"/></g>`)}
 </svg>`
}
