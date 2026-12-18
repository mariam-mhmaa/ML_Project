const bell=document.querySelector('#help')
bell.onclick=()=>{
 document.querySelector('dialog').showModal()
 if(!matchMedia('(prefers-reduced-motion: reduce)').matches)
  bell.querySelector('svg').animate([{transform:'rotate(-8deg)'},{transform:'rotate(8deg)'},{transform:'rotate(0)'}],240)
 const Audio=window.AudioContext||window.webkitAudioContext
 if(Audio){
 const ctx=new Audio()
 for(const hz of [1046,2096,3120]){
 const tone=ctx.createOscillator(),gain=ctx.createGain()
 tone.frequency.value=hz
 gain.gain.value=.045
 gain.gain.exponentialRampToValueAtTime(.0001,ctx.currentTime+1.3)
 tone.connect(gain).connect(ctx.destination)
 tone.start();tone.stop(ctx.currentTime+1.4)
 }
 setTimeout(()=>ctx.close(),1600)
 }
}
