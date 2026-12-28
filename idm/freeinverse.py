from freelearn import *
import csv
x,y,a=read('held.npz')
t.manual_seed(427)
shuf=t.randperm(len(x))
def rmse(pred,truth):return float((pred-truth).square().mean().sqrt())
with open('free_inverse.csv','w') as f,t.inference_mode():
 w=csv.writer(f);w.writerow(['model','seed','n','actual_goal_RMSE','shuffled_delta_RMSE','no_motion_RMSE','zero_action_RMSE','thumb','fingers','roll','pitch'])
 for s in [2701,2702,2703]:
    for m in ['MLP','JEPA']:
        net=Net();net.load_state_dict(t.load(f'free_{m}_{s}.pt',weights_only=True));net.eval()
        now=x[:,dims];target=y[:,dims];pred=net(x,target)[0]
        row=[m,s,len(x),rmse(pred,a),rmse(net(x,now+(target-now)[shuf])[0],a),rmse(net(x,now)[0],a),rmse(t.zeros_like(a),a),*(pred-a).square().mean(0).sqrt().tolist()]
        w.writerow(row);print(row[:7])
