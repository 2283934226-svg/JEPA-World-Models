const fs=require('fs')
const dict={};global.document={getElementById:id=>dict[id]??={value:({ep:36,ms:160,seed:'2701',model:'GRU-JEPA',avg:'avg',cond:'real',domain:'unseen',obj:'true'})[id],selectedIndex:({force:8,world:1,limA:0,limB:3})[id]}};global.setInterval=()=>{};
eval(fs.readFileSync('replay.html','utf8').split('<script>')[1].split('</script>')[0]+`
console.log(el('final').textContent,el('value').textContent)
if(!el('results').innerHTML.includes('0.5178'))throw Error('scores')
for(let s of ['2701','2702','2703']) for(let m of ['GRU-JEPA','MLP','GRU','MLP-JEPA'])for(let kind of ['true','hidden'])for (let domain of ['unseen','seen','interpolation',...D.limits.map(String)]) for(let c of ['real','hidden','shuffled']){
 el('seed').value=s;el('model').value=m;el('obj').value=kind;el('cond').value=c;el('domain').value=domain;el('avg').value='single';plot()
 if(el('chart').innerHTML.includes('NaN')||el('results').innerHTML.split('<tr').length!==6||el('results').innerHTML.includes('NaN'))throw Error(domain)}
for(let f=0;f<10;f++)for(let l=0;l<6;l++)for(let w=0;w<2;w++){el('world').selectedIndex=w;el('limB').selectedIndex=l;el('force').selectedIndex=f;draw();if(el('tracks').innerHTML.includes('NaN'))throw Error('tracks')}
console.log('replay OK')
`)
