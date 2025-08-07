import grpc
from concurrent import futures
import numpy as np
import logging
from google.protobuf import empty_pb2

# gRPC generated modules
from grpc_files.grpc_gen import planner_pb2, planner_pb2_grpc

# Planner and status enums
from coverage_planner import CoveragePlanner, PlannerStatus, HeuristicType

# Matplotlib for visualization
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# Настройка логирования
logging.basicConfig(level=logging.INFO,
                    format='[%(asctime)s] %(levelname)s: %(message)s',
                    datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)

# Функция визуализации траектории
cp_debug_level = 0

def plot_map(target_map, trajectory, map_name="map", params_str=""):
    # Карта: target_map[row][col]
    movement = [[-1, 0], [0, -1], [1, 0], [0, 1]]
    action = [-1, 0, 1, 2]

    fig, ax = plt.subplots()
    status_color_ref = {
        PlannerStatus.STANDBY: 'black',
        PlannerStatus.COVERAGE_SEARCH: 'royalblue',
        PlannerStatus.NEARST_UNVISITED_SEARCH: 'darkturquoise',
        PlannerStatus.FOUND: 'mediumseagreen',
        PlannerStatus.NOT_FOUND: 'red'
    }
    cmap = mpl.colors.ListedColormap([
        'w', 'k', 'gold', status_color_ref[PlannerStatus.FOUND], status_color_ref[PlannerStatus.NOT_FOUND]
    ])
    norm = mpl.colors.BoundaryNorm([0, 1, 2, 3, 4, 5], cmap.N)

    # Копируем карту, чтобы не изменять оригинал
    target_map_ref = np.copy(target_map)
    last = trajectory[-1]
    # last[1]=row, last[2]=col
    idx = 3 if last[6] == PlannerStatus.FOUND else 4
    target_map_ref[last[1]][last[2]] = idx
    ax.imshow(target_map_ref, interpolation='none', cmap=cmap, norm=norm)

    # Стрелки траектории
    for step in trajectory[:-1]:
        row, col, ori, _, next_act, status = step[1], step[2], step[3], step[4], step[5], step[6]
        # вычисляем индекс движения через массив action
        mov_idx = (ori + action[next_act]) % len(movement)
        dr, dc = movement[mov_idx]
        # Отрисовываем стрелку из (col, row)
        ax.arrow(col, row, dc, dr,
                 width=0.1,
                 color=status_color_ref[status],
                 length_includes_head=True)

    # Начальная ориентация
    init = trajectory[0]
    row0, col0, ori0 = init[1], init[2], init[3]
    dir_dr, dir_dc = movement[ori0]
    # Сдвиг на половину
    ax.arrow(col0 - dir_dc/2, row0 - dir_dr/2,
             dir_dc, dir_dr,
             width=0.1,
             color='deeppink',
             length_includes_head=True,
             head_length=0.2)

    init = trajectory[0]
    row0, col0, ori0 = init[1], init[2], init[3]
    dir_dr, dir_dc = movement[ori0]
    # Сдвиг на половину
    ax.arrow(col0 - dir_dc/2, row0 - dir_dr/2,
             dir_dc, dir_dr,
             width=0.1,
             color='deeppink',
             length_includes_head=True,
             head_length=0.2)

    # Легенда
    legend_elements = [
        Line2D([0], [0], color=status_color_ref[PlannerStatus.COVERAGE_SEARCH], lw=1,
               marker='>', markerfacecolor=status_color_ref[PlannerStatus.COVERAGE_SEARCH], label='Coverage Search'),
        Line2D([0], [0], color=status_color_ref[PlannerStatus.NEARST_UNVISITED_SEARCH], lw=1,
               marker='>', markerfacecolor=status_color_ref[PlannerStatus.NEARST_UNVISITED_SEARCH], label='A* Search'),
        Line2D([0], [0], marker='s', color='w', label='Start',
               markerfacecolor='gold', markersize=10),
        Line2D([0], [0], marker='s', color='w', label='End',
               markerfacecolor=status_color_ref[last[6]], markersize=10),
        Line2D([0], [0], marker='s', color='w', label='Obstacle',
               markerfacecolor='k', markersize=10)
    ]
    ax.legend(handles=legend_elements, bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.title(f"Coverage Path Planning - {map_name}\n{params_str}")
    plt.tight_layout()
    filename = f"output_images/{map_name}.png"
    plt.savefig(filename, bbox_inches='tight')
    logger.info(f"Plot saved to {filename}")
    plt.show()
    plt.close(fig)

class CoveragePlannerServicer(planner_pb2_grpc.CoveragePlannerServicer):
    def Plan(self, request, context):
        grid = np.array([row.cells for row in request.rows], dtype=int)
        logger.info(f"Received map: shape={grid.shape}")

        cp = CoveragePlanner(grid)
        cp.set_debug_level(cp_debug_level)
        # Запускаем с теми же параметрами, что и в desktop-скрипте
        cp.start(
            initial_orientation=3,
            cp_heuristic=HeuristicType.HORIZONTAL,
            a_star_heuristic=HeuristicType.HORIZONTAL
        )
        status = cp.compute()
        found, steps, cost, trajectory, _ = cp.result()
        logger.info(f"Result: status={status.name}, found={found}, steps={steps}, cost={cost:.2f}")

        # Визуализация
        plot_map(grid, trajectory, map_name="grpc_map", params_str=f"status={status.name}")
        return empty_pb2.Empty()


def serve(port=50051):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    planner_pb2_grpc.add_CoveragePlannerServicer_to_server(CoveragePlannerServicer(), server)
    server.add_insecure_port(f'[::]:{port}')
    server.start()
    logger.info(f"gRPC server started on port {port}")
    server.wait_for_termination()

if __name__ == '__main__':
    serve()
