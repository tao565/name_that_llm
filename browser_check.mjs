// Optional end-to-end browser check. Start a disposable headless Edge on port 9225.
import {writeFile} from 'node:fs/promises';
let tabs;
for(let attempt=0;attempt<40;attempt++){
 try{tabs=await(await fetch('http://127.0.0.1:9225/json')).json();break}catch(error){if(attempt===39)throw error;await new Promise(r=>setTimeout(r,500))}
}
const tab=tabs.find(t=>t.type==='page');
const ws=new WebSocket(tab.webSocketDebuggerUrl);
await new Promise((resolve,reject)=>{ws.onopen=resolve;ws.onerror=reject});
let seq=0;const pending=new Map();
ws.onmessage=({data})=>{const x=JSON.parse(data);if(x.id&&pending.has(x.id)){const {resolve,reject}=pending.get(x.id);pending.delete(x.id);x.error?reject(Error(JSON.stringify(x.error))):resolve(x.result)}};
function send(method,params={}){return new Promise((resolve,reject)=>{const id=++seq;pending.set(id,{resolve,reject});ws.send(JSON.stringify({id,method,params}))})}
async function evaluate(expression){const x=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(x.exceptionDetails)throw Error(JSON.stringify(x.exceptionDetails));return x.result.value}
try{
 await send('Emulation.setDeviceMetricsOverride',{width:1440,height:1100,deviceScaleFactor:1,mobile:false});
 await send('Page.navigate',{url:'http://127.0.0.1:7862'});
 let ready=false;
 for(let i=0;i<60;i++){await new Promise(r=>setTimeout(r,500));try{ready=await evaluate("document.getElementById('run') && !document.getElementById('run').disabled")}catch{}if(ready)break}
 if(!ready)throw Error('Model did not become ready');
 await evaluate("document.getElementById('example').click(); document.getElementById('run').click()");
 let count=0;
 for(let i=0;i<30;i++){await new Promise(r=>setTimeout(r,300));count=await evaluate("document.querySelectorAll('.rank').length");if(count===5)break}
 if(count!==5)throw Error('Five candidate results were not rendered');
 const names=await evaluate("Array.from(document.querySelectorAll('.rank-name')).map(x=>x.innerText)");
 console.log('Browser example -> predict -> 5 rankings: PASS',names);
 let screenshot=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:true});
 await writeFile('outputs/preview_result.png',Buffer.from(screenshot.data,'base64'));
 await evaluate("document.getElementById('text').value='';document.getElementById('run').click()");
 await new Promise(r=>setTimeout(r,500));
 const error=await evaluate("document.getElementById('results').textContent");
 if(!error.includes('请先输入'))throw Error('Empty input error was not rendered');
 console.log('Browser empty-input feedback: PASS');
 await send('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:true});
 if(await evaluate('document.documentElement.scrollWidth > innerWidth'))throw Error('Mobile layout overflows');
 screenshot=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:true});
 await writeFile('outputs/preview_mobile.png',Buffer.from(screenshot.data,'base64'));
 console.log('Mobile layout width: PASS');
}finally{await send('Browser.close').catch(()=>{});ws.close()}
