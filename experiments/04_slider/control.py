"""Observationally matched worlds under one force. Switch the force after 160 ms."""
import csv
from slider import mj, np, OUT, G, DT, K, V

def trial(m,mu):
    model=mj.MjModel.from_xml_string(f'<mujoco><option timestep="{DT}"/><worldbody><body><joint type="slide" axis="1 0 0" frictionloss="{m*mu*G}"/><geom type="box" size=".03 .03 .03" mass="{m}"/></body></worldbody></mujoco>')
    d=mj.MjData(model)
    d.qvel[0]=V
    positions=[0.]
    for force in [.3*G]*8+[5.]*8:
        d.qfrc_applied[0]=force
        mj.mj_step(model,d,nstep=K)
        positions.append(d.qpos[0])
    return np.array(positions)

if __name__=='__main__':
    x=trial(1.2,.2)
    y=trial(2.,.1)
    assert max(abs(x[:9]-y[:9]))<1e-12 and abs(x[-1]-y[-1])>.008
    print('Final separation in mm',1000*abs(x[-1]-y[-1]))
    with open(OUT/'matched_control.csv','w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['t_ms','previous_force_N','x_A_m','x_B_m','separation_mm'])
        for i,(a,b) in enumerate(zip(x,y)):
            w.writerow([20*i,'' if i==0 else .3*G if i<=8 else 5,a,b,abs(a-b)*1000])
