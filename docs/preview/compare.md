# SO-101 gripper comparison

Both files are named `so101_new_calib_fixed.xml`. The first is in `out/contacts/`. The second is in `out/dynamics/` and adds damping and armature to all six joints. The final line gives the gripper angle in radians after 100 ms of the same applied torque.

    Model comparison | REVIEW | 12 property changes
    so101_new_calib_fixed.xml -> so101_new_calib_fixed.xml
    Total body mass    0.632006 -> 0.632006 kg
    Observed contact pairs    0 removed, 0 added
    joint.elbow_flex  armature    [0.0] -> [0.01]
    joint.elbow_flex  damping    [0.0] -> [0.1]
    joint.gripper  armature    [0.0] -> [0.01]
    joint.gripper  damping    [0.0] -> [0.1]
    joint.shoulder_lift  armature    [0.0] -> [0.01]
    joint.shoulder_lift  damping    [0.0] -> [0.1]
    joint.shoulder_pan  armature    [0.0] -> [0.01]
    joint.shoulder_pan  damping    [0.0] -> [0.1]
    joint.wrist_flex  armature    [0.0] -> [0.01]
    joint.wrist_flex  damping    [0.0] -> [0.1]
    joint.wrist_roll  armature    [0.0] -> [0.01]
    joint.wrist_roll  damping    [0.0] -> [0.1]
    Matched simulation    0.1 s, 50 steps
    Peak body position difference    0.00354937 m (gripper_frame_link)
    Peak joint rotation difference    0.376935 rad
    Peak joint translation difference    0 m
    gripper displacement    0.37730576 -> 0.00037111784 rad (-99.9% magnitude)
