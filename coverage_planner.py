import math

import numpy as np
import copy
from enum import Enum, IntEnum, auto


class PlannerStatus(Enum):
    STANDBY = auto()
    COVERAGE_SEARCH = auto()
    NEARST_UNVISITED_SEARCH = auto()
    MOVE_TO_OBJECT = auto()
    FOUND = auto()
    NOT_FOUND = auto()
    MOVE_TO_EXIT = auto()
    MOVE_TO_ANOTHER_ROOM = auto()

class HeuristicType(Enum):
    MANHATTAN = auto()
    CHEBYSHEV = auto()
    VERTICAL = auto()
    HORIZONTAL = auto()


class CoveragePlanner():

    def __init__(self, map_open, cone_height=2, base_angle=math.pi/6):
        self.map_grid = map_open

        # Possible movements in x and y axis
        self.movement = [[-1,  0],  # up
                         [0, -1],    # left
                         [1,  0],    # down
                         [0,  1]]    # right

        # Readable description['up', 'left', 'down', 'right']
        self.movement_name = ['^', '<', 'v', '>']

        # Possible actions performed by the robot
        self.action = [-1, 0, 1, 2]
        self.action_name = ['R', '#', 'L', 'B']  # Right,Forward,Left,Backwards
        self.action_cost = [.2, .1, .2, .4]

        # A star movement cost
        self.a_star_movement_cost = [1, 1, 1, 1]
        self.cone_height = cone_height
        self.base_angle = base_angle

        self.cone_alpha = math.pi/2 - base_angle
        #r = h * tan(α) = h / tan(β)
        self.cone_R = int(round(cone_height / math.tan(base_angle)))
        self.cone_R_debug = (cone_height / math.tan(base_angle))
        # currente position [x, y, orientation (default = 0)]
        self.current_pos = self.get_start_position()
        self.detected_goal = None
        # Trajectory list of points
        self.current_trajectory = []
        self.current_trajectory_annotations = []

        # The grid that accumulate the visited positions in the map
        self.coverage_grid = np.copy(map_open)

        # The FSM variable
        self.state_ = PlannerStatus.STANDBY

        # Heuristic types of each search algorithm
        self.a_star_heuristic = HeuristicType.MANHATTAN
        self.cp_heuristic = HeuristicType.VERTICAL

        self.debug_level = -1

    # Set the debug level
    # Determine how much information is going to be shown in the terminal
    def set_debug_level(self, level):
        self.debug_level = level

    def compute(self):
        self.printd("compute", "{}".format(self.state_.name), 1)
        print(self.cone_R)
        print(self.cone_R_debug)
        while self.compute_non_blocking():
            pass
        return self.state_

    # The finite state machine that will handle searching strategy
    # Returns True if search is not finished

    def compute_non_blocking(self):
        self.printd("compute_non_blocking", "{}".format(self.state_.name), 1)
        searching = False

        # Start the FSM by switching through the self.state_ attribute
        if self.state_ == PlannerStatus.COVERAGE_SEARCH:

            # Search using coverage_search algorithm
            heuristic = self.create_heuristic(
                self.current_pos, self.cp_heuristic)
            res = self.coverage_search(self.current_pos, heuristic)

            if res[1] == []:
                self.coverage_grid = res[2]
                self.state_ = PlannerStatus.MOVE_TO_OBJECT
                return True
            # Update the current position to the final search position
            self.current_pos = [res[1][-1][1], res[1][-1][2], res[1][-1][3]]

            self.append_trajectory(res[1], "CS")
            if res[1][-1][6] == PlannerStatus.FOUND:
                self.state_ = PlannerStatus.FOUND
                return False

            # Update the current coverage_grid
            self.coverage_grid = res[2]

            # Check if path was successfully found. If not, try to find the closest unvisited position
            self.state_ = PlannerStatus.NEARST_UNVISITED_SEARCH
            searching = True


        elif self.state_ == PlannerStatus.NEARST_UNVISITED_SEARCH:

            # Search using a_star_search_closest_unvisited algorithm
            heuristic = self.create_heuristic(
                self.current_pos, self.a_star_heuristic)
            res = self.a_star_search_closest_unvisited(
                self.current_pos, heuristic)

            # In case a path was found
            if res[0]:
                # Update the current position to the final search position
                self.current_pos = [res[1][-1][1],
                                    res[1][-1][2], res[1][-1][3]]

                self.append_trajectory(res[1], "A*")

                # Set FSM to do a coverage search again
                self.state_ = PlannerStatus.COVERAGE_SEARCH
                searching = True

            # If no path was found, just finish searching
            else:
                self.state_ = PlannerStatus.MOVE_TO_EXIT
                if len(self.current_trajectory) > 0:
                    self.current_trajectory[-1][6] = PlannerStatus.MOVE_TO_EXIT
        elif self.state_ == PlannerStatus.MOVE_TO_OBJECT:

            goal = self.detected_goal
            heuristic = self.create_heuristic(goal, self.a_star_heuristic)
            found, segment, _, cost, steps = self.a_star_to_goal(self.current_pos, goal, heuristic)
            if found:
                self.append_trajectory(segment, "A*-to-OBJ")
                self.state_ = PlannerStatus.FOUND
            else:
                self.state_ = PlannerStatus.NOT_FOUND
            return False
        elif self.state_ == PlannerStatus.MOVE_TO_EXIT:
            # Пытаемся добраться до ближайшей клетки с отметкой выхода (4)
            if not self.go_to_nearest(4):
                self.state_ = PlannerStatus.NOT_FOUND
            else:
                self.state_ = PlannerStatus.MOVE_TO_ANOTHER_ROOM


        elif self.state_ == PlannerStatus.MOVE_TO_ANOTHER_ROOM:
            print("сбросили")
            print("cone_R:", self.cone_R)
            print("cone_height:", self.cone_height)
            print("base_angle:", self.base_angle)
            # Пытаемся добраться до входа в другую комнату (5)
            if not self.go_to_nearest(5):
                self.state_ = PlannerStatus.NOT_FOUND
            else:
                self.state_ = PlannerStatus.COVERAGE_SEARCH
                searching = True


        else:
            self.printd("compute_non_blocking",
                        "Invalid state given, stop FSM", 0)

        return searching

    # Restart initial position, coverage grid and trajectory list, and set ready to start searching
    def start(self, initial_orientation=0, a_star_heuristic=None, cp_heuristic=None):

        # Set current position to the given map start position
        self.current_pos = self.get_start_position(
            orientation=initial_orientation)
        self.detected_goal = None
        self.coverage_grid = np.copy(self.map_grid)
        self.current_trajectory = []
        self.current_trajectory_annotations = []

        if cp_heuristic is not None:
            self.cp_heuristic = cp_heuristic
        if a_star_heuristic is not None:
            self.a_star_heuristic = a_star_heuristic

        self.state_ = PlannerStatus.COVERAGE_SEARCH
        self.printd("start", " Search set to start at {}, trajectory and coverage grid is cleared".format(
            self.current_pos), debug_level=1)

    def coverage_search(self, initial_pos, heuristic):

        closed = np.copy(self.coverage_grid)
        x, y, o = initial_pos
        closed[x][y] = 6


        if self.map_grid[x][y] == 3:
            return [True, [[0, x, y, o, None, None, PlannerStatus.COVERAGE_SEARCH]], closed, 0, 0]


        trajectory = [[0, x, y, o, None, None, PlannerStatus.COVERAGE_SEARCH]]
        complete_coverage = False
        resign = False

        while not complete_coverage and not resign:

            cone_cells = self.get_cone_cells(x, y, o)


            targets = [(i, j) for i, j in cone_cells if self.map_grid[i][j] == 3]
            if targets:
                self.detected_goal = min(targets, key=lambda pt: abs(pt[0] - x) + abs(pt[1] - y))
                return [True, [], closed, 0, 0]

            for i, j in cone_cells:
                closed[i][j] = 6

            if not targets:
                found2, seg2, _, cost2, steps2 = self.a_star_search_closest_unvisited(
                    [x, y, o],
                    self.create_heuristic([x, y], self.a_star_heuristic)
                )
                if found2 and len(seg2) > 0:
                    return [True, seg2, closed, cost2, steps2]


            if self.check_full_coverage(self.map_grid, closed):
                complete_coverage = True
                break

            v_prev, x_prev, y_prev, o_prev, _, _, _ = trajectory[-1]
            possible_next = []
            for action_idx, turn in enumerate(self.action):
                o2 = (o_prev + turn) % len(self.movement)
                dx, dy = self.movement[o2]
                x2, y2 = x_prev + dx, y_prev + dy
                if 0 <= x2 < self.map_grid.shape[0] and 0 <= y2 < self.map_grid.shape[1]:
                    if closed[x2][y2] in [0, 3] and self.map_grid[x2][y2] != 1:
                        cost2 = v_prev + self.action_cost[action_idx] + heuristic[x2][y2]
                        possible_next.append([cost2, x2, y2, o2, action_idx])

            if not possible_next:
                resign = True
                break


            possible_next.sort(key=lambda t: t[0])
            v2, x2, y2, o2, a2 = possible_next[0]
            trajectory[-1][5] = a2
            trajectory.append([v2, x2, y2, o2, None, None, PlannerStatus.COVERAGE_SEARCH])
            closed[x2][y2] = 6


            if self.map_grid[x2][y2] == 3:
                trajectory[-1][6] = PlannerStatus.FOUND

                return [True,
                        trajectory,
                        closed,
                        self.calculate_trajectory_cost(trajectory),
                        len(trajectory) - 1]

            x, y, o = x2, y2, o2


        total_cost = self.calculate_trajectory_cost(trajectory)
        total_steps = len(trajectory) - 1
        return [not resign, trajectory, closed, total_cost, total_steps]

    # Find the shortest path between init and goal coords based on the A* Search algorithm
    def a_star_search_closest_unvisited(self, initial_pos, heuristic):

        # Create a reference grid for visited positions
        closed = np.zeros_like(self.map_grid)
        closed[initial_pos[0]][initial_pos[1]] = 6

        if self.debug_level > 1:
            self.printd("a_star_search_closest_unvisited",
                        "initial closed grid:", 2)
            print(closed)

        # Movement orientation at the A* visited positions
        orientation = np.full(
            (np.size(self.map_grid, 0), np.size(self.map_grid, 1)), -1)

        # Added the given A* initial position with its associated costs to the "open" list
        # "open" is a list of valid positions to expand: [[f, g, x, y]]
        # g: accumulated a* movement_cost (start it with 0 cost)
        # f: total cost = a*_movement_cost + heuristic_cost at given position
        # x,y: given position
        x = initial_pos[0]
        y = initial_pos[1]
        g = 0
        f = g + heuristic[x][y]
        open = [[f, g, x, y]]

        found = False  # Whether a unvisited position is found or not
        resign = False  # flag set if we can't find expand

        while not found and not resign:
            self.printd("a_star_search_closest_unvisited",
                        " open: {}".format(open), 2)

            # If there isn't any more positions to expand, the unvisited position could not be found, then resign
            if len(open) == 0:
                resign = True
                self.printd("a_star_search_closest_unvisited",
                            " Fail to find a path", 2)

            # Otherwise expand search again
            else:

                # Sort open positions list by total cost, in descending order and reverse it to pop the element with lowest total cost
                open.sort(key=lambda x: x[0])  # +heuristic[x[1]][x[2]])
                open.reverse()
                next = open.pop()

                # update current search x,y,g
                x = next[2]
                y = next[3]
                g = next[1]

                # Check if a unvisited position was found
                if self.coverage_grid[x][y] == 0:
                    found = True
                else:
                    # calculate the possible next coords
                    for i in range(len(self.movement)):
                        x_next = x + self.movement[i][0]
                        y_next = y + self.movement[i][1]

                        # Check if it is out of the map boundaries
                        if x_next >= 0 and x_next < len(self.map_grid) and y_next >= 0 and y_next < len(self.map_grid[0]):
                            # Check if this position was already visited or if it is a visitable position on the map
                            if closed[x_next][y_next] in [0, 3] and self.map_grid[x_next][y_next] != 1:
                                g2 = g + self.a_star_movement_cost[i]
                                f = g2 + heuristic[x_next][y_next]
                                open.append([f, g2, x_next, y_next])
                                closed[x_next][y_next] = 6
                                orientation[x_next][y_next] = i

        # initialize the trajectory
        trajectory = []

        # If path was found, then build the trajectory.
        # x and y at this point represents the last position on the search, which is the unvisited position
        if found:

            # Add the last position to the trajectory list, with both actions as None (they will be set later)
            trajectory = [
                [0, x, y, orientation[x][y], None, None, self.state_]]

            # Add the initial orientation to the orientation matrix
            orientation[initial_pos[0]][initial_pos[1]] = initial_pos[2]

            # Go backwards from the unvisited position founded to this search inital position
            # the 0 postfix means that this variable referes to the predecessor position, as
            # this process below starts from the final position to the start position of the A*
            while (x != initial_pos[0] or y != initial_pos[1]):
                # Calculate the path predecessor position
                x0 = x - self.movement[orientation[x][y]][0]
                y0 = y - self.movement[orientation[x][y]][1]
                # The predecessor orientation is the one on the orientation matrix
                o0 = orientation[x0][y0]
                # The predecessor action will be set in the next iteration (its the next action of one position before it)
                a0 = None

                # Compute the required action index to get from the predecessor position to current iteration position
                a = (trajectory[-1][3]-o0 + 1) % len(self.action)

                # Update the successor position "action_performed_to_get_here" with the current next_action
                trajectory[-1][4] = a

                # Add the predecessor position and actions to the trajectory list
                trajectory.append([0, x0, y0, o0, a0, a, self.state_])

                # update x and y with the predecessor position, for next iteration
                x = x0
                y = y0

            trajectory.reverse()

        if self.debug_level > 1:
            self.printd("a_star_search_closest_unvisited", "Heuristic: ", 2)
            print(heuristic)

            self.printd("a_star_search_closest_unvisited", "Orientation: ", 2)
            print(orientation)

            self.printd("a_star_search_closest_unvisited", "Policy: ", 2)
            self.print_policy_map(trajectory, [])

            self.printd("[a_star_search_closest_unvisited", "Trajectory: ", 2)
            self.print_trajectory(trajectory)

        total_cost = self.calculate_trajectory_cost(trajectory)
        total_steps = len(trajectory)-1

        self.printd("a_star_search_closest_unvisited", "found: {}, total_steps: {}, total_cost: {}".format(
            found, total_steps, total_cost), 1)

        # Pack the standard response
        # trajectory:   [value , x, y, orientation, action_performed_to_get_here, next_action, current_state_]
        # res:          [Success?, trajectory, final_coverage_grid,total_cost_actions,total_steps]
        res = [found, trajectory, None, total_cost, total_steps]
        return res

    def a_star_to_goal(self, initial_pos, goal, heuristic):
        closed = np.zeros_like(self.map_grid)
        closed[initial_pos[0]][initial_pos[1]] = 6
        open_list = [[heuristic[initial_pos[0]][initial_pos[1]], 0, *initial_pos[:2]]]
        orientation = np.full(self.map_grid.shape, -1)

        found = False
        while open_list and not found:
            open_list.sort(key=lambda x: x[0])
            f, g, x, y = open_list.pop(0)

            if (x, y) == tuple(goal):
                found = True
                break

            for i, (dx, dy) in enumerate(self.movement):
                x2, y2 = x + dx, y + dy
                if 0 <= x2 < self.map_grid.shape[0] and 0 <= y2 < self.map_grid.shape[1]:
                    if closed[x2][y2] == 0 and self.map_grid[x2][y2] != 1:
                        g2 = g + self.a_star_movement_cost[i]
                        f2 = g2 + heuristic[x2][y2]
                        open_list.append([f2, g2, x2, y2])
                        closed[x2][y2] = 1
                        orientation[x2][y2] = i

        if not found:
            return [False, [], None, 0, 0]

        traj = [[0, goal[0], goal[1], orientation[goal[0]][goal[1]], None, None, self.state_]]
        x, y = goal
        while (x, y) != tuple(initial_pos[:2]):
            i = orientation[x][y]
            x0, y0 = x - self.movement[i][0], y - self.movement[i][1]
            o0 = orientation[x0][y0] if orientation[x0][y0] >= 0 else initial_pos[2]
            a = (traj[-1][3] - o0 + 1) % len(self.action)
            traj[-1][4] = a
            traj.append([0, x0, y0, o0, None, a, self.state_])
            x, y = x0, y0

        traj.reverse()
        cost = self.calculate_trajectory_cost(traj)
        return [True, traj, None, cost, len(traj) - 1]

    # Merge the two given grids and return True if all visitable positions were visited
    def check_full_coverage(self, grid, closed):
        for x in range(grid.shape[0]):
            for y in range(grid.shape[1]):
                if grid[x][y] == 0 and closed[x][y] != 6:
                    return False
        return True

    # Return the Manhattan heuristic at given target point
    def go_to_nearest(self, target):
        start = self.current_pos
        best_traj = None
        best_cost = float('inf')

        for i in range(self.map_grid.shape[0]):
            for j in range(self.map_grid.shape[1]):
                if self.map_grid[i][j] != target:
                    continue

                # A* внутренняя логика
                heuristic = np.zeros_like(self.map_grid)
                closed = np.zeros_like(self.map_grid)
                closed[start[0]][start[1]] = 6
                open_list = [[0, 0, start[0], start[1]]]  # [f, g, x, y]
                orientation = np.full(self.map_grid.shape, -1)

                found = False
                while open_list and not found:
                    open_list.sort(key=lambda x: x[0])
                    f, g, x, y = open_list.pop(0)

                    if (x, y) == (i, j):  # цель достигнута
                        found = True
                        break

                    for k, (dx, dy) in enumerate(self.movement):
                        x2, y2 = x + dx, y + dy
                        if 0 <= x2 < self.map_grid.shape[0] and 0 <= y2 < self.map_grid.shape[1]:
                            if closed[x2][y2] == 0 and self.map_grid[x2][y2] != 1:
                                g2 = g + self.a_star_movement_cost[k]
                                f2 = g2 + heuristic[x2][y2]
                                open_list.append([f2, g2, x2, y2])
                                closed[x2][y2] = 1
                                orientation[x2][y2] = k

                if not found:
                    continue

                # Построение траектории (обратным ходом)
                traj = [[0, i, j, orientation[i][j], None, None, self.state_]]
                x, y = i, j
                while (x, y) != tuple(start[:2]):
                    k = orientation[x][y]
                    x0 = x - self.movement[k][0]
                    y0 = y - self.movement[k][1]
                    o0 = orientation[x0][y0] if orientation[x0][y0] >= 0 else start[2]
                    a = (traj[-1][3] - o0 + 1) % len(self.action)
                    traj[-1][4] = a
                    traj.append([0, x0, y0, o0, None, a, self.state_])
                    x, y = x0, y0

                traj.reverse()
                cost = self.calculate_trajectory_cost(traj)

                if cost < best_cost:
                    best_cost = cost
                    best_traj = traj

        if best_traj is not None:
            self.append_trajectory(best_traj, f"go_to_{target}")
            self.current_pos = [
                best_traj[-1][1],  # x
                best_traj[-1][2],  # y
                best_traj[-1][3]  # orientation
            ]
            return True
        else:
            return False

    def get_cone_cells(self, x, y, o):

        cells = []
        theta = o * (math.pi / 2)
        n, m = len(self.map_grid), len(self.map_grid[0])

        for dx in range(-self.cone_R, self.cone_R + 1):
            for dy in range(-self.cone_R, self.cone_R + 1):
                x2, y2 = x + dx, y + dy

                if dx * dx + dy * dy > self.cone_R ** 2:
                    continue

                if not (0 <= x2 < n and 0 <= y2 < m):
                    continue

                phi = math.atan2(dy, dx)
                delta = (phi - theta + math.pi) % (2 * math.pi) - math.pi
                if abs(delta) > self.cone_alpha:
                    continue

                cells.append((x2, y2))
        return cells
    def create_manhattan_heuristic(self, target_point):
        heuristic = np.zeros_like(self.map_grid)
        for x in range(len(heuristic)):
            for y in range(len(heuristic[0])):
                heuristic[x][y] = abs(x-target_point[0])+abs(y-target_point[1])
        return heuristic

    # Return the Chebyshev heuristic at given target point
    def create_chebyshev_heuristic(self, target_point):
        heuristic = np.zeros_like(self.map_grid)
        for x in range(len(heuristic)):
            for y in range(len(heuristic[0])):
                heuristic[x][y] = max(
                    abs(x-target_point[0]), abs(y-target_point[1]))
        return heuristic

    # Return the horizontal heuristic at given target point
    def create_horizontal_heuristic(self, target_point):
        heuristic = np.zeros_like(self.map_grid)
        for x in range(len(heuristic)):
            for y in range(len(heuristic[0])):
                heuristic[x][y] = abs(x-target_point[0])
        return heuristic

    # Return the vertical heuristic at given target point
    def create_vertical_heuristic(self, target_point):
        heuristic = np.zeros_like(self.map_grid)
        for x in range(len(heuristic)):
            for y in range(len(heuristic[0])):
                heuristic[x][y] = abs(y-target_point[1])
        return heuristic

    # Return the requested heuristic at the given target_point
    def create_heuristic(self, target_point, heuristic_type):
        heuristic = np.zeros_like(self.map_grid)
        for x in range(len(heuristic)):
            for y in range(len(heuristic[0])):
                if heuristic_type == HeuristicType.MANHATTAN:
                    heuristic[x][y] = abs(
                        x-target_point[0]) + abs(y-target_point[1])
                elif heuristic_type == HeuristicType.CHEBYSHEV:
                    heuristic[x][y] = max(
                        abs(x-target_point[0]), abs(y-target_point[1]))
                elif heuristic_type == HeuristicType.HORIZONTAL:
                    heuristic[x][y] = abs(x-target_point[0])
                elif heuristic_type == HeuristicType.VERTICAL:
                    heuristic[x][y] = abs(y-target_point[1])
        return heuristic

    # Return the initial x, y and orientation of the current map grid
    def get_start_position(self, orientation=0):
        for x in range(len(self.map_grid)):
            for y in range(len(self.map_grid[0])):
                if(self.map_grid[x][y] == 2):
                    return [x, y, orientation]

    # Append the given trajectory to the main trajectory
    def append_trajectory(self, new_trajectory, algorithm_ref):
        # If already has trajectory positions, remove duplicated positions by joining actions
        # and add a special obs at the end of the new first position list
        if len(self.current_trajectory) > 0 and len(new_trajectory) > 0:
            # As each search is only dependent of the current position, the
            # "action_performed_to_get_here" of the last accumulated trajectory
            # element has to be copied to the first element of the new trajectory.
            new_trajectory[0][4] = self.current_trajectory[-1][4]

            # Add a special annotation to be shown at the policy map
            self.current_trajectory_annotations.append(
                [new_trajectory[0][1], new_trajectory[0][2], algorithm_ref])

            # remove the duplicated position
            self.current_trajectory.pop()

        # Add the computed path to the trajectory list
        for t in new_trajectory:
            self.current_trajectory.append(t)

    # Return the trajectory total cost
    def calculate_trajectory_cost(self, trajectory):
        cost = 0

        # Sum up the actions cost of each step
        for t in trajectory:
            if t[5] is not None:
                cost += self.action_cost[t[5]]
        return cost

    # Return a numpy array containing only the xy of the trajectory
    def get_xy_trajectory(self, trajectory):
        if type(trajectory) == list:
            if type(trajectory[0]) == list:
                return [t[1:3] for t in trajectory]
                # return np.array([t[1:3] for t in trajectory])
            return trajectory[1:3]
            # return np.array(trajectory[1:3])
        return []
        # return np.empty((0, 2))

    # Return the search results: [found?, total_steps, total_cost, trajectory, xy_trajectory]
    def result(self):
        found = self.state_ == PlannerStatus.FOUND
        total_steps = len(self.current_trajectory)-1
        total_cost = self.calculate_trajectory_cost(self.current_trajectory)
        xy_trajectory = self.get_xy_trajectory(self.current_trajectory)

        res = [found, total_steps, total_cost,
               self.current_trajectory, xy_trajectory]
        return res

    # Print a summary of the searching results
    def show_results(self):
        self.printd("show_results",
                    "Presenting the current searching results:\n")
        self.printd("show_results",
                    "Final status: {}".format(self.state_.name))
        # The last element just point to the last trajectory position, it is not a step done.
        self.printd("show_results", "Total steps: {}".format(
            len(self.current_trajectory)-1))
        self.printd("show_results", "Total cost: {:.2f}".format(
            self.calculate_trajectory_cost(self.current_trajectory)))
        if self.debug_level > 0:
            self.print_trajectory(self.current_trajectory)
        self.print_policy_map()

    # Print trajectory data
    def print_trajectory(self, trajectory):
        self.printd("print_trajectory", "Trajectory data:\n")
        print("{}\t{}\t{}\t{}\t{}\t{}".format(
            "l_cost", "x", "y", "orient.", "act_in", "act_next"))
        for t in trajectory:
            print("{:.2f}\t{}\t{}\t{}\t{}\t{}\t{}".format(
                t[0], t[1], t[2], t[3], t[4], t[5], t[6].name))

    # Print a given map grid with regular column width
    def print_map(self, m):
        for row in m:
            s = "["
            for i in range(len(m[0])):
                if type(row[i]) is str:
                    s += row[i]
                else:
                    s += "{:.1f}".format(row[i])
                if i is not (len(m[0])-1):
                    s += "\t,"
                else:
                    s += "\t]"
            print(s)

    # Compute and print the current policy map based on the trajectory list
    def print_policy_map(self, trajectory=None, trajectory_annotations=None):
        policy = [[" " for row in range(len(self.map_grid[0]))]
                  for col in range(len(self.map_grid))]

        # Place the reference of obstacles
        for col in range(len(self.map_grid[0])):
            for row in range(len(self.map_grid)):
                if self.map_grid[row][col] == 1:
                    policy[row][col] = "XXXXXX"

        if trajectory == None:
            trajectory = self.current_trajectory

        if trajectory_annotations == None:
            trajectory_annotations = self.current_trajectory_annotations

        # Place the next action names in each position
        for t in trajectory:
            if t[5] is not None:
                policy[t[1]][t[2]] += self.action_name[t[5]]

        # Place the annotations on the map
        trajectory_annotations.append(
            [trajectory[0][1], trajectory[0][2], "STA"])
        trajectory_annotations.append(
            [trajectory[-1][1], trajectory[-1][2], "END"])

        for t in trajectory_annotations:
            policy[t[0]][t[1]] += "@"+t[2]

        self.printd("print_policy_map", "Policy Map:\n")
        self.print_map(policy)

    # Print helper function with the standarized printing structure
    # [function_name] message
    def printd(self, f, m, debug_level=0):
        if debug_level <= self.debug_level:
            print("["+f+"] "+m)
