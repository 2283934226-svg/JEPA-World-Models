const f=require('fs'),e={};global.document={getElementById:id=>e[id]??={value:({seed:2701,zone:'active',type:'C',model:'GRU-JEPA'})[id]}}
eval(f.readFileSync('explore.html','utf8').split('<script>')[1].split('</script>')[0]+`
if(D.data.length!==36)throw Error('sample')
for(const a of D.data)for(const m of D.models){
 E('seed').value=a.seed;E('zone').value=a.zone;E('type').value=a.case;E('model').value=m;render()
 if(E('rows').innerHTML.split('<tr').length!==11||E('rows').innerHTML.includes('NaN'))throw Error('table')
 if(m==='GRU-JEPA'&&a.case==='C'&&!E('story').innerHTML.includes('正确'))throw Error('C')
}
console.log('36 examples × 5 methods OK')
`)
