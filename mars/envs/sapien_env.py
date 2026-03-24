import math

import numpy as np

try:
    import sapien

    HAS_SAPIEN = True
except ImportError:
    HAS_SAPIEN = False


class ArticulationEnv:
    """SAPIEN-based environment for articulated object observation.

    Provides 16 viewpoints around an articulated object, renders RGB-D,
    and extracts point clouds and ground-truth joint parameters.
    """

    CATEGORIES_REVOLUTE = [
        "Laptop",
        "Door",
        "Fridge",
        "Microwave",
        "Toilet",
        "FoldingChair",
        "Window",
        "Safe",
        "Oven",
        "WashingMachine",
    ]
    CATEGORIES_PRISMATIC = [
        "Drawer",
        "StorageFurniture",
        "Table",
        "TrashCan",
    ]

    def __init__(self, cfg):
        if not HAS_SAPIEN:
            raise ImportError("SAPIEN is required. Install with: pip install sapien")

        self.width = cfg.get("camera_width", 600)
        self.height = cfg.get("camera_height", 600)
        self.num_viewpoints = cfg.get("num_viewpoints", 16)
        elevations = cfg.get("elevations", [30, 60])
        num_azimuths = cfg.get("num_azimuths", 8)

        self.viewpoints = self._compute_viewpoints(elevations, num_azimuths)

        self.scene = None
        self.articulation = None
        self.camera = None
        self.current_viewpoint = 0

    def _compute_viewpoints(self, elevations, num_azimuths, radius=2.0):
        """Compute camera positions uniformly distributed on a sphere."""
        viewpoints = []
        for elev_deg in elevations:
            elev_rad = math.radians(elev_deg)
            for i in range(num_azimuths):
                azim_rad = 2 * math.pi * i / num_azimuths
                x = radius * math.cos(elev_rad) * math.cos(azim_rad)
                y = radius * math.cos(elev_rad) * math.sin(azim_rad)
                z = radius * math.sin(elev_rad)
                viewpoints.append(np.array([x, y, z], dtype=np.float32))
        return viewpoints

    def reset(self, urdf_path, joint_state=None):
        """Load an articulated object and optionally set joint state."""
        if self.scene is not None:
            self.scene = None

        self.scene = sapien.Scene()
        self.scene.set_ambient_light([0.5, 0.5, 0.5])
        self.scene.add_directional_light([0, 1, -1], [0.5, 0.5, 0.5])

        loader = self.scene.create_urdf_loader()
        loader.fix_root_link = True
        self.articulation = loader.load(urdf_path)

        if joint_state is not None:
            joints = self.articulation.get_active_joints()
            if len(joints) > 0:
                qpos = np.zeros(len(joints), dtype=np.float32)
                qpos[0] = joint_state
                self.articulation.set_qpos(qpos)

        self.camera = self.scene.add_camera(
            name="main_camera",
            width=self.width,
            height=self.height,
            fovy=np.deg2rad(60),
            near=0.01,
            far=10.0,
        )

        self.current_viewpoint = 0
        self._set_camera_viewpoint(0)
        self.scene.step()
        self.scene.update_render()

        return self.get_observation()

    def _set_camera_viewpoint(self, viewpoint_idx):
        """Move camera to specified viewpoint, looking at object center.

        SAPIEN 3 camera convention: x-forward, y-left, z-up.
        """
        pos = self.viewpoints[viewpoint_idx]
        forward = -pos / np.linalg.norm(pos)
        left = np.cross([0, 0, 1], forward).astype(np.float32)
        left = left / np.linalg.norm(left)
        up = np.cross(forward, left)

        mat44 = np.eye(4, dtype=np.float32)
        mat44[:3, :3] = np.stack([forward, left, up], axis=1)
        mat44[:3, 3] = pos

        self.camera.entity.set_pose(sapien.Pose(mat44))
        self.current_viewpoint = viewpoint_idx

    def set_camera(self, viewpoint_idx):
        """Set camera to a specific viewpoint and re-render."""
        self._set_camera_viewpoint(viewpoint_idx)
        self.scene.update_render()
        self.camera.take_picture()
        return self.get_observation()

    def get_observation(self):
        """Get current observation from camera."""
        self.camera.take_picture()

        rgba = self.camera.get_picture("Color")
        rgb = (rgba[:, :, :3] * 255).astype(np.uint8)

        position = self.camera.get_picture("Position")  # (H, W, 4)
        # channel 3 < 1 indicates a valid (non-background) pixel
        valid_mask = position[:, :, 3] < 1
        depth = -position[:, :, 2]
        depth[~valid_mask] = 0.0

        seg = self.camera.get_picture("Segmentation")  # (H, W, 4)
        seg_link_ids = seg[:, :, 1]  # channel 1 = actor/link level ID

        points = self._depth_to_point_cloud(depth, position=position)

        return {
            "rgb": rgb,
            "depth": depth,
            "position": position,
            "points": points,
            "seg_link_ids": seg_link_ids,
            "viewpoint_idx": self.current_viewpoint,
        }

    def _depth_to_point_cloud(self, depth, num_points=4096, position=None):
        """Convert the SAPIEN position buffer to world-coordinate point clouds."""
        if position is None:
            position = self.camera.get_picture("Position")

        valid = (depth > 0) & (position[:, :, 3] < 1)
        if not np.any(valid):
            return np.zeros((num_points, 3), dtype=np.float32)

        # SAPIEN's Position texture is in OpenGL camera coordinates.
        # Transform the raw xyz values directly into world coordinates to keep
        # the same part aligned across different views.
        points_cam = position[:, :, :3][valid]

        model = self.camera.get_model_matrix()
        points_world = points_cam @ model[:3, :3].T + model[:3, 3]

        if len(points_world) > num_points:
            idx = np.random.choice(len(points_world), num_points, replace=False)
            points_world = points_world[idx]
        elif len(points_world) < num_points:
            pad_idx = np.random.choice(
                len(points_world), num_points - len(points_world), replace=True
            )
            points_world = np.concatenate([points_world, points_world[pad_idx]], axis=0)

        return points_world.astype(np.float32)

    def get_part_point_cloud(
        self,
        depth,
        seg_link_ids,
        target_link_id,
        num_points=4096,
        position=None,
    ):
        """Back-project one link's points into a consistent world frame.

        Returns:
            (points, num_raw_points): point cloud array of shape (num_points, 3)
                and the number of valid pixels before padding/sampling.
        """
        if position is None:
            position = self.camera.get_picture("Position")

        valid = (depth > 0) & (position[:, :, 3] < 1) & (seg_link_ids == target_link_id)
        num_raw_points = int(np.count_nonzero(valid))

        if num_raw_points == 0:
            return np.zeros((num_points, 3), dtype=np.float32), 0

        points_cam = position[:, :, :3][valid]

        model = self.camera.get_model_matrix()
        points_world = points_cam @ model[:3, :3].T + model[:3, 3]

        if len(points_world) > num_points:
            idx = np.random.choice(len(points_world), num_points, replace=False)
            points_world = points_world[idx]
        elif len(points_world) < num_points:
            pad_idx = np.random.choice(
                len(points_world), num_points - len(points_world), replace=True
            )
            points_world = np.concatenate(
                [points_world, points_world[pad_idx]], axis=0
            )

        return points_world.astype(np.float32), num_raw_points

    def _get_joint_and_index(self, target_link_id=None):
        """Resolve an active joint and its qpos index for a target link."""
        joints = self.articulation.get_active_joints()
        if len(joints) == 0:
            return None, None

        if target_link_id is None:
            return joints[0], 0

        for joint_index, joint in enumerate(joints):
            child_id = joint.get_child_link().entity.per_scene_id
            if child_id == target_link_id:
                return joint, joint_index

        return None, None

    def set_joint_state(self, joint_state, target_link_id=None):
        """Set one active joint state on the current articulation and re-render."""
        joint, joint_index = self._get_joint_and_index(target_link_id)
        if joint is None:
            return

        del joint
        joints = self.articulation.get_active_joints()
        qpos = np.array(self.articulation.get_qpos(), dtype=np.float32)
        if len(qpos) != len(joints):
            qpos = np.zeros(len(joints), dtype=np.float32)
        qpos[joint_index] = joint_state
        self.articulation.set_qpos(qpos)
        self.scene.step()
        self.scene.update_render()

    def get_links_info(self):
        """Return info about each link: id, name, and whether it's movable."""
        links = self.articulation.get_links()
        active_joints = self.articulation.get_active_joints()
        movable_link_ids = {j.get_child_link().entity.per_scene_id for j in active_joints}
        return [
            {
                "link_id": link.entity.per_scene_id,
                "name": link.get_name(),
                "movable": link.entity.per_scene_id in movable_link_ids,
            }
            for link in links
        ]

    def get_ground_truth(self, target_link_id=None):
        """Get ground-truth joint parameters for one target link or the first joint."""
        joint, joint_index = self._get_joint_and_index(target_link_id)
        if joint is None:
            return None

        joint_type_str = joint.type

        if "revolute" in joint_type_str.lower():
            joint_type = 0
        else:
            joint_type = 1

        joint_pose = joint.get_global_pose()

        axis_local = np.array([1, 0, 0], dtype=np.float32)
        rot = joint_pose.to_transformation_matrix()[:3, :3]
        axis_world = rot @ axis_local
        axis_world = axis_world / np.linalg.norm(axis_world)

        origin_world = joint_pose.p

        qpos = self.articulation.get_qpos()
        state = qpos[joint_index] if len(qpos) > joint_index else 0.0

        limits = joint.get_limits()

        return {
            "joint_type": joint_type,
            "joint_axis": axis_world,
            "joint_origin": np.array(origin_world, dtype=np.float32),
            "joint_state": float(state),
            "joint_limit": limits,
        }

    def close(self):
        self.scene = None
