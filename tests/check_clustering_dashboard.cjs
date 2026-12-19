/* Execute the actual offline dashboard script with a small DOM test double.
 * This checks control logic; it does not claim a real-browser layout test.
 * Optional standalone command: node tests/check_clustering_dashboard.cjs
 */
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');

class Element {
  constructor(id) { this.id=id; this.value=''; this.textContent=''; this.innerHTML=''; this.options=[]; this.listeners={}; }
  replaceChildren(...options) { this.options=options; this.value=options[0]?.value ?? ''; }
  addEventListener(type, callback) { this.listeners[type]=callback; }
  querySelectorAll(selector) {
    if(selector!=='[data-trial]') throw new Error('Unexpected selector: '+selector);
    return [...this.innerHTML.matchAll(/data-trial="([^"]+)"/g)].map(match=>{
      const button=new Element('button'); button.dataset={trial:match[1]}; return button;
    });
  }
}

function verify(reportFolder=null) {
  const root=path.resolve(__dirname,'..');
  const folder=path.join(root,'outputs','clustering','final_investigation');
  const html=fs.readFileSync(path.join(folder,'index.html'),'utf8');
  const payload=html.match(/<script id="payload" type="application\/json">([\s\S]*?)<\/script>/)[1];
  const script=html.match(/<script>\s*([\s\S]*?)<\/script>/)[1];
  const elements=new Map([...html.matchAll(/\bid="([^"]+)"/g)].map(match=>[match[1],new Element(match[1])]));
  elements.get('payload').textContent=payload;
  elements.get('algorithm').value='all';
  const get=id=>{ assert(elements.has(id),'Unknown control: '+id); return elements.get(id); };
  const context=vm.createContext({document:{getElementById:get},Option:function(text,value){this.text=text;this.value=value;}});
  vm.runInContext(script,context,{timeout:5000});
  const checks=[];
  function check(name, callback) { callback(); checks.push(name); }
  const change=(id,value,event='change')=>{get(id).value=value;get(id).listeners[event]();};
  check('Initial render shows all 77 trial roles',()=>assert.match(get('row-count').textContent,/77 of 77/));
  check('Default candidate is the retained approved diagonal GMM',()=>{
    assert.match(get('parameters').textContent,/"covariance_type": "diag"/);
    assert.match(get('trial-origin').textContent,/FINAL approved configuration/);
  });
  check('All 12 figure choices are present',()=>assert.equal(get('figure-choice').options.length,12));
  change('figure-category','GMM');
  check('Figure category filters to three GMM figures',()=>assert.equal(get('figure-choice').options.length,3));
  change('figure-choice','gmm_regularization');
  check('Figure and download paths update together',()=>{
    assert.equal(get('figure-image').src,'figures/gmm_regularization.png');
    assert.equal(get('svg-download').href,'figures/gmm_regularization.svg');
    assert(fs.existsSync(path.join(folder,get('figure-image').src)));
  });
  change('algorithm','gmm');change('search','tied','input');
  check('Algorithm and text filters compose',()=>{
    assert.match(get('experiment-table').innerHTML,/gmm-timing-2-tied/);
    assert(!get('experiment-table').innerHTML.includes('kmeans-compact'));
    assert(!get('experiment-table').innerHTML.includes('gmm-timing-2-diag'));
  });
  change('search','','input');change('algorithm','kmeans');change('stage','weight_one_factor');
  check('Stage filter finds exactly the four one-factor controls',()=>assert.match(get('row-count').textContent,/4 of 77/));
  change('search','no-such-configuration','input');
  check('Empty search results remain usable',()=>assert.match(get('row-count').textContent,/0 of 77/));
  change('candidate','gmm-timing-1-diag-0.005-3');
  check('One-component scores display N/A',()=>assert.match(get('metrics').innerHTML,/N\/A/));
  change('candidate','gmm-timing-2-tied-0.01-3');
  check('Shortlist profiles and stability render for the candidate',()=>{
    assert.match(get('profile-detail').innerHTML.replaceAll(',',''),/8150/);
    assert.match(get('stability-detail').innerHTML,/sample/);
    assert.match(get('stability-detail').innerHTML,/0.98626/);
  });
  change('candidate','kmeans-compact-4-lloyd-10-TotalOfSpecialRequests-1');
  check('Weight-control profiles fall back to the one-factor table',()=>assert.match(get('profile-detail').innerHTML,/Validation profiles/));
  check('Full outcome-blind recommendations are visible',()=>assert.match(get('reasoning').innerHTML,/BIC/));
  const result={method:'Actual dashboard JavaScript executed against a DOM test double',real_browser_test:false,
    real_browser_limitation:'This harness checks control logic only. See the GUI review for browser availability.',
    passed:checks.length,checks};
  fs.writeFileSync(path.join(reportFolder??folder,'dashboard_checks.json'),JSON.stringify(result,null,2)+'\n');
  return result;
}

module.exports=verify;
if(require.main===module) console.log(JSON.stringify(verify(),null,2));
