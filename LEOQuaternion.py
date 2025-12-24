import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial.transform import Rotation as R

# 1. Function
def normalize(v):
    norm = np.linalg.norm(v)
    if norm < 1e-9: 
        return v
    return v / norm

def quaternion_lerp(q_start, q_end, t):
    q_mixed = (1 - t) * q_start + t * q_end
    return normalize(q_mixed)

def quaternion_slerp(q_start, q_end, t):
    q_start = normalize(q_start)
    q_end = normalize(q_end)
    dot = np.dot(q_start, q_end)

    if dot < 0.0:
        q_start = -q_start
        dot = -dot
        
    dot = np.clip(dot, -1.0, 1.0)
    
    if dot > 0.9995:
        result = q_start + t * (q_end - q_start)
        return normalize(result)
        
    theta_0 = np.arccos(dot)
    sin_theta_0 = np.sin(theta_0)
    theta = theta_0 * t
    
    s0 = np.cos(theta) - dot * np.sin(theta) / sin_theta_0
    s1 = np.sin(theta) / sin_theta_0
    
    return (s0 * q_start) + (s1 * q_end)

# 2. Setup Data
steps = 50
t_values = np.linspace(0, 1, steps)

vec_initial = np.array([1.0, 0.0, 0.0]) 
q_start = np.array([1.0, 0.0, 0.0, 0.0])

raw_axis = np.array([1.0, 1.0, 1.0]) #--------------------------------------------
axis_rot = normalize(raw_axis)
angle = 120 #--------------------------------------------
angle_rot = np.radians(angle)

q_end = np.array([np.cos(angle_rot/2)] + list(axis_rot * np.sin(angle_rot/2)))

# 3. Calcs SLERP and LERP
slerp_quats = np.array([quaternion_slerp(q_start, q_end, t) for t in t_values])

scipy_quats = slerp_quats[:, [1, 2, 3, 0]] 
rotations = R.from_quat(scipy_quats)
path_vectors = rotations.apply(vec_initial) 
path_x, path_y, path_z = path_vectors.T

dot_check = np.dot(q_start, q_end)
q_start_lerp = q_start
if dot_check < 0:
    q_start_lerp = -q_start
lerp_quats = np.array([quaternion_lerp(q_start_lerp, q_end, t) for t in t_values])

# 4. Plot Sphere
fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection='3d')

u, v = np.mgrid[0:2*np.pi:30j, 0:np.pi:15j]
x = np.cos(u)*np.sin(v)
y = np.sin(u)*np.sin(v)
z = np.cos(v)
ax.plot_wireframe(x, y, z, color="gray", alpha=0.1)

# Helper Axis
def draw_axis(ax, vector, color, label):
    length = 1.3 
    ax.plot([0, vector[0]*length], [0, vector[1]*length], [0, vector[2]*length], 
            color=color, linestyle='--', linewidth=1, alpha=0.7)
    if label:
        ax.text(vector[0]*length, vector[1]*length, vector[2]*length, 
                label, color=color, fontsize=12, fontweight='bold')

draw_axis(ax, [1,0,0], 'red', 'X')   
draw_axis(ax, [0,1,0], 'green', 'Y') 
draw_axis(ax, [0,0,1], 'blue', 'Z') 
draw_axis(ax, axis_rot, 'purple', 'Axis')

# Vectors
ax.quiver(0, 0, 0, path_x[0], path_y[0], path_z[0], 
          color='green', arrow_length_ratio=0.1, linewidth=3, label='Start')
ax.quiver(0, 0, 0, path_x[-1], path_y[-1], path_z[-1], 
          color='red', arrow_length_ratio=0.1, linewidth=3, label='End')
ax.plot(path_x, path_y, path_z, color="blue", linewidth=2, label="SLERP Trace")

info_text = (
    f"PARAMETERS:\n"
    f"-----------------------------\n"
    f"Maneuver  : Off-Nadir Target\n"
    f"Slew Angle: {angle:.1f}°\n"
    f"Algorithm : SLERP (Quaternion)\n"
    f"Axis Vec  : [{raw_axis[0]:.1f}, {raw_axis[1]:.1f}, {raw_axis[2]:.1f}]\n"
    f"Path      : Great Circle"
)
plt.figtext(0.02, 0.70, info_text, fontsize=11, fontfamily='monospace',
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='black'))

ax.set_box_aspect([1, 1, 1]) 
limit = 1.3
ax.set_xlim([-limit, limit])
ax.set_ylim([-limit, limit])
ax.set_zlim([-limit, limit])
ax.set_axis_off() 
ax.set_title(f"Satelite Orientation Change\n(Pointing Vector)", fontsize=14)
ax.legend(loc='upper right')
plt.tight_layout()
plt.show() 

# 5. Plot stats
plt.figure(figsize=(10, 5))

# Quaternions plot
plt.subplot(1, 2, 1)
plt.plot(t_values, slerp_quats[:,0], label='w')
plt.plot(t_values, slerp_quats[:,1], label='x')
plt.plot(t_values, slerp_quats[:,2], label='y')
plt.plot(t_values, slerp_quats[:,3], label='z')
plt.title(f"Quaternion Components over Time (SLERP)\n(Slew Angle: {angle:.1f}°)", fontsize=11)
plt.xlabel("Normalized Time (t)")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True)

# Angular velocity plot
def calc_velocity_profile(quats):
    q_curr = quats[1:]
    q_prev = quats[:-1]
    dots = np.abs(np.sum(q_curr * q_prev, axis=1))
    dots = np.clip(dots, -1.0, 1.0)
    return 2 * np.arccos(dots)

vel_slerp = calc_velocity_profile(slerp_quats)
vel_lerp  = calc_velocity_profile(lerp_quats) 

plt.subplot(1, 2, 2)
plt.plot(t_values[1:], vel_slerp, color='red', linewidth=2, label='SLERP')
plt.plot(t_values[1:], vel_lerp, color='orange', linestyle='--', linewidth=2, label='LERP')

plt.title("Angular Displacement per Step\n(Proof of Constant Velocity)", fontsize=11)
plt.xlabel("Normalized Time (t)")
plt.ylabel("Delta Angle (rad/step)")
plt.legend()
plt.grid(True)

all_vels = np.concatenate([vel_slerp, vel_lerp])
y_min, y_max = np.min(all_vels), np.max(all_vels)
margin = (y_max - y_min) * 0.2
if margin == 0: margin = 0.01
plt.ylim(y_min - margin, y_max + margin)

plt.tight_layout()
plt.show()