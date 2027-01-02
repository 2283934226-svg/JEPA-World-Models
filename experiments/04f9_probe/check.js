const fs=require('fs'),elements={};global.document={getElementById:id=>elements[id]??={}};
eval(fs.readFileSync('explore.html','utf8').split('<script>')[1].split('</script>')[0]+`
console.log($('status').textContent);
if(!$('status').textContent.includes('排序正确')||!$('status').textContent.includes('1 / 2'))throw Error('wrong default');
let k=0;
for(let i=0;i<db.length;i++)for(let m=0;m<names.length;m++)for(let s=0;s<3;s++)for(let d=0;d<8;d++)for(let f=0;f<2;f++){
  for(const [a,v] of Object.entries({case:i,model:m,seed:s,draw:d,force:f}))$(a).value=v;
  render();k++;if(/NaN|undefined/.test($('deltas').innerHTML+$('rows').innerHTML))throw Error('invalid output');
}
console.log(k,'combinations checked')`)
