const bell=document.querySelector('#help')
// --- Open the help box ---
//Clicking the bell opens the help box
bell.onclick=()=>{
 document.querySelector('dialog').showModal()
 //We skip the bell animation if the user prefers less movement
 if(!matchMedia('(prefers-reduced-motion: reduce)').matches)
  bell.querySelector('svg').animate([{transform:'rotate(-8deg)'},{transform:'rotate(8deg)'},{transform:'rotate(0)'}],240)
 const Audio=window.AudioContext||window.webkitAudioContext
 // --- Play the bell sound ---
 //We create the bell sound in the browser by playing several tones together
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
