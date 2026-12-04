# Modified for the GeoDP3 distribution (2026): integration and/or attribution notices.
# Original upstream copyright and license terms are retained; see NOTICE and THIRD_PARTY_NOTICES.md.
import pickle, os
import numpy as np
import pdb
from copy import deepcopy
import zarr
import shutil
import argparse
import yaml
import cv2
import h5py


def load_hdf5(dataset_path):
    if not os.path.isfile(dataset_path):
        print(f"Dataset does not exist at \n{dataset_path}\n")
        exit()

    with h5py.File(dataset_path, "r") as root:
        left_gripper, left_arm = (
            root["/joint_action/left_gripper"][()],
            root["/joint_action/left_arm"][()],
        )
        right_gripper, right_arm = (
            root["/joint_action/right_gripper"][()],
            root["/joint_action/right_arm"][()],
        )
        vector = root["/joint_action/vector"][()]
        pointcloud = root["/pointcloud"][()]

    return left_gripper, left_arm, right_gripper, right_arm, vector, pointcloud


def main():
    parser = argparse.ArgumentParser(description="Process some episodes.")
    parser.add_argument(
        "task_name",
        type=str,
        help="The name of the task (e.g., beat_block_hammer)",
    )
    parser.add_argument("task_config", type=str)
    parser.add_argument(
        "expert_data_num",
        type=int,
        help="Number of episodes to process (e.g., 50)",
    )
    args = parser.parse_args()

    task_name = args.task_name
    num = args.expert_data_num
    task_config = args.task_config

    current_file_path = os.path.abspath(__file__)
    script_dir = os.path.dirname(current_file_path)
    project_dir = os.path.abspath(os.path.join(script_dir, ".."))          # policy/GeoDP3
    robotwin_root = os.path.abspath(os.path.join(script_dir, "../../.."))
    load_dir = os.path.join(robotwin_root, "data", str(task_name), str(task_config))

    total_count = 0

    save_dir = os.path.join(project_dir, "data", f"{task_name}-{task_config}-{num}.zarr")
    print("load_dir =", load_dir)
    print("save_dir =", save_dir)

    if os.path.exists(save_dir):
        raise FileExistsError(f"Output already exists: {save_dir}; choose a new output location.")

    current_ep = 0

    zarr_root = zarr.group(save_dir)
    zarr_data = zarr_root.create_group("data")
    zarr_meta = zarr_root.create_group("meta")

    point_cloud_arrays = []
    episode_ends_arrays, action_arrays, state_arrays, joint_action_arrays = (
        [],
        [],
        [],
        [],
    )

    while current_ep < num:
        print(f"processing episode: {current_ep + 1} / {num}", end="\r")

        load_path = os.path.join(load_dir, f"data/episode{current_ep}.hdf5")
        (
            left_gripper_all,
            left_arm_all,
            right_gripper_all,
            right_arm_all,
            vector_all,
            pointcloud_all,
        ) = load_hdf5(load_path)

        for j in range(0, left_gripper_all.shape[0]):

            pointcloud = pointcloud_all[j]
            joint_state = vector_all[j]

            if j != left_gripper_all.shape[0] - 1:
                point_cloud_arrays.append(pointcloud)
                state_arrays.append(joint_state)
            if j != 0:
                joint_action_arrays.append(joint_state)

        current_ep += 1
        total_count += left_gripper_all.shape[0] - 1
        episode_ends_arrays.append(total_count)

    print()
    try:
        episode_ends_arrays = np.array(episode_ends_arrays)
        state_arrays = np.array(state_arrays, dtype=np.float32)
        point_cloud_arrays = np.array(point_cloud_arrays, dtype=np.float32)
        joint_action_arrays = np.array(joint_action_arrays, dtype=np.float32)

        print("episode_ends_arrays.shape =", episode_ends_arrays.shape)
        print("state_arrays.shape =", state_arrays.shape)
        print("point_cloud_arrays.shape =", point_cloud_arrays.shape)
        print("joint_action_arrays.shape =", joint_action_arrays.shape)

        if state_arrays.size == 0:
            raise ValueError("state_arrays is empty")
        if point_cloud_arrays.size == 0:
            raise ValueError("point_cloud_arrays is empty")
        if joint_action_arrays.size == 0:
            raise ValueError("joint_action_arrays is empty")

        compressor = zarr.Blosc(cname="zstd", clevel=3, shuffle=1)

        state_chunk_size = (min(100, max(1, state_arrays.shape[0])), state_arrays.shape[1])
        joint_chunk_size = (min(100, max(1, joint_action_arrays.shape[0])), joint_action_arrays.shape[1])

        # point_cloud 可能是 [N, P, C]，也可能是更高维，chunk 维度必须完全匹配
        point_cloud_chunk_size = tuple(
            [min(100, max(1, point_cloud_arrays.shape[0]))] + list(point_cloud_arrays.shape[1:])
        )

        print("state_chunk_size =", state_chunk_size)
        print("joint_chunk_size =", joint_chunk_size)
        print("point_cloud_chunk_size =", point_cloud_chunk_size)

        zarr_data.create_dataset(
            "point_cloud",
            data=point_cloud_arrays,
            chunks=point_cloud_chunk_size,
            overwrite=True,
            compressor=compressor,
        )

        zarr_data.create_dataset(
            "state",
            data=state_arrays,
            chunks=state_chunk_size,
            dtype="float32",
            overwrite=True,
            compressor=compressor,
        )

        zarr_data.create_dataset(
            "action",
            data=joint_action_arrays,
            chunks=joint_chunk_size,
            dtype="float32",
            overwrite=True,
            compressor=compressor,
        )

        zarr_meta.create_dataset(
            "episode_ends",
            data=episode_ends_arrays,
            dtype="int64",
            overwrite=True,
            compressor=compressor,
        )
    except ZeroDivisionError as e:
        print("If you get a `ZeroDivisionError: division by zero`, check that `data/pointcloud` in the task config is set to true.")
        raise 
    except Exception as e:
        print(f"An unexpected error occurred ({type(e).__name__}): {e}")
        raise

if __name__ == "__main__":
    main()
