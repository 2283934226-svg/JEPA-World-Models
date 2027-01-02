"""Exercise offline replay with system Python and GTK WebKit 4.0."""
from pathlib import Path
import gi
gi.require_version('WebKit2','4.0')
gi.require_version('Gtk','3.0')
from gi.repository import WebKit2 as wk,Gtk,GLib
v=wk.WebView.new_with_context(wk.WebContext.new_ephemeral())
test="""(()=>{
 let count=0;
 for(let k=0;k<6;k++)for(let m=0;m<5;m++)for(let s=0;s<3;s++)for(let r=0;r<8;r++){
  for(let [id,i] of [['pair',k],['method',m],['seed',s],['draw',r]])el(id).selectedIndex=i;
  update(); el(count%2?'contact':'turn').click();
  if(+tick.value!==(count%2?h:tau)||!(h<tau)||el('table').rows.length!==2||
     el('chart').querySelectorAll('polyline').length!==2||
     /NaN|undefined|Infinity/.test(document.querySelector('main').innerHTML)) throw Error('replay '+count);
  count++;
 }
 return count;
})()"""
done=[]
def checked(v,res):
    try:done.append(v.run_javascript_finish(res).get_js_value().to_int32())
    finally:Gtk.main_quit()
def load(v,stage):
    if stage==wk.LoadEvent.FINISHED:v.run_javascript(test,None,checked)
v.connect('load-changed',load)
v.load_uri(Path('replay.html').resolve().as_uri())
GLib.timeout_add(30000,Gtk.main_quit)
Gtk.main()
assert done==[720],done
print('720 replay combinations passed')
