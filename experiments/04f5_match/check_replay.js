const fs=require('fs'),dict={};global.document={getElementById:id=>dict[id]??={value:({ms:160,method:'CR',rep:'avg',domain:'avg'})[id],selectedIndex:({force:8,limB:3,level:2})[id]||0}};global.setInterval=()=>{};
eval(fs.readFileSync('replay.html','utf8').split('<script>')[1].split('</script>')[0]+`
console.log(el('final').textContent,el('oracle').innerHTML)
if(!el('results').innerHTML.includes('0.9131'))throw Error('scores')
for(let w=0;w<2;w++)for(let s=0;s<3;s++)for(let b=0;b<8;b++)for(let l=0;l<3;l++){
 el('world').selectedIndex=w;el('seed').selectedIndex=s;el('draw').selectedIndex=b;el('level').selectedIndex=l;detail()
 if(el('ind').innerHTML.split('<tr>').length!==6||el('ind').innerHTML.includes('NaN'))throw Error('choice')
 for(let f=0;f<10;f++){go(f);el('ms').value=160;draw();if(el('tracks').innerHTML.includes('NaN'))throw Error('traj')}
}
for(let s of ['2701','2702','2703','avg'])for(let d of ['128','152','180','avg'])for(let m of ['raw','CR','KR']){
 el('method').value=m;el('rep').value=s;el('domain').value=d;plot()
 if(el('results').innerHTML.split('<tr>').length!==7)throw Error('summary')
}
console.log('Replay passed')
`)
