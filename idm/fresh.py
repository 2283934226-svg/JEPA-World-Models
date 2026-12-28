# Shape catalog locked before running the holdout
import os
import mujoco as mj
import numpy as np
K=mj.mjtGeom
NEW=(
 ('cylinder49x34',K.mjGEOM_CYLINDER,[.0245,.017,0],.017,0),
 ('cylinder61x58',K.mjGEOM_CYLINDER,[.0305,.029,0],.029,0),
 ('box34x58x38',K.mjGEOM_BOX,[.017,.029,.019],.019,1),
 ('box58x32x44',K.mjGEOM_BOX,[.029,.016,.022],.022,1),
 ('ellipsoid38x62x40',K.mjGEOM_ELLIPSOID,[.020,.031,.019],.019,2),
 ('ellipsoid56x36x50',K.mjGEOM_ELLIPSOID,[.028,.025,.018],.018,2),
 ('capsule38x72',K.mjGEOM_CAPSULE,[.019,.017,0],.036,2),
 ('capsule44x60',K.mjGEOM_CAPSULE,[.022,.008,0],.030,2))
if os.getenv('ORIGINAL')=='1':
    NEW=NEW[:4]+(
 ('ellipsoid38x62x40',K.mjGEOM_ELLIPSOID,[.019,.031,.020],.020,2),
 ('ellipsoid56x36x50',K.mjGEOM_ELLIPSOID,[.028,.018,.025],.025,2))+NEW[6:]
def oval(x,y,z):return (f'oval{x}x{y}x{z}',K.mjGEOM_ELLIPSOID,[x/2000,y/2000,z/2000],z/2000,2)
def cap(d,h):return (f'cap{d}x{h}',K.mjGEOM_CAPSULE,[d/2000,(h-d)/2000,0],h/2000,2)
if os.getenv('GROUP')=='train':
    NEW=(oval(42,56,36),oval(60,46,38),oval(44,64,42),oval(54,52,34),cap(36,68),cap(40,64),cap(42,76),cap(46,62))
else:
    NEW=(oval(46,60,38),oval(58,48,36),cap(37,74),cap(43,66))+NEW[4:]
