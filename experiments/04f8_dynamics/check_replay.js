const fs=require("fs"),nodes={};
global.document={getElementById:id=>nodes[id]??={value:id==="time"?160:0}};
global.requestAnimationFrame=()=>1;
global.cancelAnimationFrame=()=>{};
eval(fs.readFileSync("replay.html","utf8").split("<script>")[1].split("</script>")[0]+`
console.log($('delta').textContent, $('estimate').textContent);
for(let i=0;i<data.length;i++){
 $('example').value=i;$('example').onchange();
 if(i===0&&(!$('parts').innerHTML.includes('-4.612') && !$('delta').textContent.includes('-4.612')))throw Error('wrong example');
 for(let j=0;j<4;j++){
  $('limit').value=j;
  for(let t=0;t<=160;t++){$('time').value=t;draw();if(/NaN|undefined/.test($('graph').innerHTML)) throw Error('invalid position')}
  for(let m=0;m<5;m++)for(let s=0;s<3;s++)for(let b=0;b<8;b++){
    $('model').value=m;$('seed').value=s;$('trial').value=b;draw()
    if(/NaN|undefined/.test($('parts').innerHTML+$('hint').textContent)||($('estimate').textContent==='—')!==(j===3))throw Error('invalid gap')
  }
 }
}
$('play').onclick();frame(0);frame(1600);if(val('time')!==80)throw Error('clock');frame(3200);if(token||val('time')!==160)throw Error('stop');
console.log('Selected examples, 4 limits, 161 frames, 5 methods, 3 seeds, 8 observations verified');
`)
