"""
In this file, you will implement code relating to simple single-agent searches.
"""

import random
import typing
import pacai.agents.searchproblem
import pacai.core.agent
import pacai.core.action
import pacai.core.board
import pacai.core.gamestate
import pacai.core.search
import pacai.pacman.board
import pacai.search.common
import pacai.search.food
import pacai.search.position
import pacai.util.containers
from collections import deque

def depth_first_search(
        problem: pacai.core.search.SearchProblem,
        heuristic: pacai.core.search.SearchHeuristic,
        rng: random.Random,
        **kwargs: typing.Any) -> pacai.core.search.SearchSolution:
    """
    A pacai.core.search.SearchProblemSolver that implements depth first search (DFS).
    This means that it will search the deepest nodes in the search tree first.
    See: https://en.wikipedia.org/wiki/Depth-first_search .
    """
    stack = [(problem.get_starting_node(), [], 0)]
    visited = set()

    while stack:
        node, path, cost = stack.pop()

        if node.position in visited:
            continue
        visited.add(node.position)

        if problem.is_goal_node(node):
            return pacai.core.search.SearchSolution(actions=path, cost=cost, goal_node=node)
        
        for successor_node in problem.get_successor_nodes(node):
            new_path = path + [successor_node.action]
            new_cost = cost + successor_node.cost

            stack.append((successor_node.node, new_path, new_cost))
    
    return pacai.core.search.SearchSolution(actions=[], cost=0, goal_node=problem.get_starting_node())
    # *** Your Code Here ***
    raise NotImplementedError('depth_first_search')

def breadth_first_search(
        problem: pacai.core.search.SearchProblem,
        heuristic: pacai.core.search.SearchHeuristic,
        rng: random.Random,
        **kwargs: typing.Any) -> pacai.core.search.SearchSolution:
    """
    A pacai.core.search.SearchProblemSolver that implements breadth first search (BFS).
    This means that it will search nodes based on what level in search tree they appear.
    See: https://en.wikipedia.org/wiki/Breadth-first_search .
    """
    queue: deque = deque()
    starting_node = problem.get_starting_node()

    if problem.is_goal_node(starting_node):
        return pacai.core.search.SearchSolution(actions=[], cost=0, goal_node=starting_node)
    
    queue.append(starting_node)
    visited_states = set()
    visited_states.add(starting_node.position)
    
    parent_map = {starting_node.position: (None, None)}
    
    while queue:
        curr_node = queue.popleft()
        
        for successor_info in problem.get_successor_nodes(curr_node):
            successor_node = successor_info.node

            if successor_node.position in visited_states:
                continue

            visited_states.add(successor_node.position)
            
            parent_map[successor_node.position] = (curr_node.position, successor_info.action)
            
            if problem.is_goal_node(successor_node):
                path = []
                node_position = successor_node.position
                while node_position != starting_node.position:
                    parent_position, action = parent_map[node_position]
                    path.append(action)
                    node_position = parent_position
                path.reverse()
                
                return pacai.core.search.SearchSolution(
                    actions=path,
                    cost=successor_info.cost,
                    goal_node=successor_node
                )
            
            queue.append(successor_node)
            
    return pacai.core.search.SearchSolution(
        actions=[],
        cost=0,
        goal_node=starting_node
    )


def uniform_cost_search(
        problem: pacai.core.search.SearchProblem,
        heuristic: pacai.core.search.SearchHeuristic,
        rng: random.Random,
        **kwargs: typing.Any) -> pacai.core.search.SearchSolution:
    """
    A pacai.core.search.SearchProblemSolver that implements uniform cost search (UCS).
    This means that it will search nodes with a lower total cost first.
    See: https://en.wikipedia.org/wiki/Dijkstra%27s_algorithm#Practical_optimizations_and_infinite_graphs .
    """
    pq = pacai.util.containers.PriorityQueue()

    pq.push((problem.get_starting_node(), [], 0), 0)

    while not pq.is_empty():
        curr, path, curr_cost = pq.pop()
        
        if curr in problem.visited_nodes:
            continue
        problem.visited_nodes.add(curr)

        if problem.is_goal_node(curr):
            return pacai.core.search.SearchSolution(path, curr_cost, curr)

        for successor_node in problem.get_successor_nodes(curr):
            next_node = successor_node.node
            node_cost = successor_node.cost
            total_cost = curr_cost + node_cost

            if next_node not in problem.visited_nodes:
                pq.push((next_node, path + [successor_node.action], total_cost), total_cost)

    # *** Your Code Here ***
    raise NotImplementedError('uniform_cost_search')

def astar_search(
        problem: pacai.core.search.SearchProblem,
        heuristic: pacai.core.search.SearchHeuristic,
        rng: random.Random,
        **kwargs: typing.Any) -> pacai.core.search.SearchSolution:
    """
    A pacai.core.search.SearchProblemSolver that implements A* search (pronounced "A Star search").
    This means that it will search nodes with a lower combined cost and heuristic first.
    See: https://en.wikipedia.org/wiki/A*_search_algorithm .
    """
    start = problem.get_starting_node()

    if problem.is_goal_node(start):
        return pacai.core.search.SearchSolution(actions=[], cost=0, goal_node=start)

    pq = pacai.util.containers.PriorityQueue()
    
    g_cost = 0
    h_cost = heuristic(start, problem)
    f_cost = g_cost + h_cost
    
    pq.push(start, f_cost)
    
    visited_states = set()
    visited_states.add(start.position)
    
    parent_map = {start.position: (None, None)}
    g_cost_map = {start.position: g_cost}

    while not pq.is_empty():
        curr_node = pq.pop()
        
        if problem.is_goal_node(curr_node):
            path = []
            node_position = curr_node.position
            
            while node_position != start.position:
                parent_position, action = parent_map[node_position]
                path.append(action)
                node_position = parent_position
            
            path.reverse()
            
            return pacai.core.search.SearchSolution(
                actions=path,
                cost=g_cost_map[curr_node.position],
                goal_node=curr_node
            )
        
        for successor_info in problem.get_successor_nodes(curr_node):
            successor_node = successor_info.node
            
            if successor_node.position in visited_states:
                continue

            visited_states.add(successor_node.position)
            
            new_g_cost = g_cost_map[curr_node.position] + successor_info.cost
            h_cost = heuristic(successor_node, problem)
            f_cost = new_g_cost + h_cost
            
            if successor_node.position not in g_cost_map or new_g_cost < g_cost_map[successor_node.position]:
                pq.push(successor_node, f_cost)
                g_cost_map[successor_node.position] = new_g_cost
                parent_map[successor_node.position] = (curr_node.position, successor_info.action)

    return pacai.core.search.SearchSolution(
        actions=[],
        cost=0,
        goal_node=start
    )
    # *** Your Code Here ***
    raise NotImplementedError('astar_search')

class CornersSearchNode(pacai.core.search.SearchNode):
    """
    A search node the can be used to represent the corners search problem.

    You get to implement this search node however you want.
    """

    def __init__(self, position, visited_corners, parent=None, action=None, cost = 0) -> None:
        """ Construct a search node to help search for corners. """

        # *** Your Code Here ***
        self._position = position
        self.visited_corners = tuple(visited_corners)
        self.parent = parent
        self.action = action
        self.cost = cost

        self.position = (self._position, self.visited_corners)

        # Remember that you can also add argument to your constructor.
    
    @property
    def node(self):
        return self

    def get_state(self):
        return (self._position, self.visited_corners)
    
    def is_goal(self):
        return all(self.visited_corners)
    
class CornersSearchProblem(pacai.core.search.SearchProblem[CornersSearchNode]):
    """
    A search problem for touching the four different corners in a board.

    You may assume that very board is surrounded by walls (e.g., (0, 0) is a wall),
    and that the position diagonally inside from the walled corner is the location we are looking for.
    For example, if we had a square board that was 10x10, then we would be looking for the following corners:
     - (1, 1) -- North-West / Upper Left
     - (1, 8) -- North-East / Upper Right
     - (8, 1) -- South-West / Lower Left
     - (8, 8) -- South-East / Lower Right
    """

    def __init__(self,
            game_state: pacai.core.gamestate.GameState,
            **kwargs: typing.Any) -> None:
        super().__init__(**kwargs)

        self._start_pos = (game_state.get_agent_position(0).row, game_state.get_agent_position(0).col)
        self.board = game_state.board
        
        corner_positions = self.board.get_corners(offset=1)
        self.corners = [
            (corner_positions[0].row, corner_positions[0].col),
            (corner_positions[1].row, corner_positions[1].col),
            (corner_positions[2].row, corner_positions[2].col),
            (corner_positions[3].row, corner_positions[3].col),
        ]

        self.corners_set = set(self.corners)

        self.starting_visited_corners = [
            False,
            False,
            False,
            False
        ]

        # *** Your Code Here ***
    def get_board_grid(self):
        return self.board.to_grid()

    def get_starting_node(self) -> CornersSearchNode:
        # *** Your Code Here ***
        start = self._start_pos
        visited = [False] * len(self.corners)
        return CornersSearchNode(start, tuple(visited), parent=None, action=None, cost=0)
        raise NotImplementedError('CornersSearchProblem.get_starting_node')

    def is_goal_node(self, node: CornersSearchNode) -> bool:
        # *** Your Code Here ***
        result = node.is_goal()
        return result
    
    # def complete(self, goal_node: CornersSearchNode) -> None:
    #     self.position_history.append(goal_node.position)

    def get_successor_nodes(self, node: CornersSearchNode) -> list[pacai.core.search.SuccessorInfo]:
        # *** Your Code Here ***

        successors: list[pacai.core.search.SuccessorInfo] = []
        (row, col), visited = node.get_state()

        current_position = pacai.core.board.Position(row, col)
        neighbors = self.board.get_neighbors(current_position)

        # self.expanded_node_count += 1

        for action, next_position in neighbors:
            r2, c2 = next_position.row, next_position.col
            
            new_visited = list(visited)
            
            if (r2, c2) in self.corners_set:
                idx = self.corners.index((r2, c2))
                if not new_visited[idx]:
                    new_visited[idx] = True
            
            successor_node = CornersSearchNode(
                (r2, c2),
                tuple(new_visited),
                parent=node,
                action=action,
                cost=node.cost + 1
            )

            successor = pacai.core.search.SuccessorInfo(
                node=successor_node,
                action=action,
                cost=1
            )
            successors.append(successor)
        
        return successors

def corners_heuristic(node: CornersSearchNode, problem: CornersSearchProblem, **kwargs: typing.Any) -> float:
    """
    A heuristic for CornersSearchProblem.

    This function should always return a number that is a lower bound
    on the shortest path from the state to a goal of the problem;
    i.e. it should be admissible.
    (You need not worry about consistency for this heuristic to receive full credit.)
    """
    (row, col), visited_corners = node.get_state()
    
    if all(visited_corners):
        return 0
    
    unvisited = []
    for i, is_visited in enumerate(visited_corners):
        if not is_visited:
            unvisited.append(problem.corners[i])
    
    if not unvisited:
        return 0
    
    current_pos = (row, col)
    
    total_distance = 0
    remaining = unvisited[:]
    pos = current_pos
    
    while remaining:
        min_dist = float('inf')
        nearest_corner = None
        
        for corner in remaining:
            dist = abs(pos[0] - corner[0]) + abs(pos[1] - corner[1])
            if dist < min_dist:
                min_dist = dist
                nearest_corner = corner
        
        total_distance += min_dist
        
        pos = nearest_corner
        remaining.remove(nearest_corner)
    
    if total_distance:
        return total_distance
    return pacai.search.common.null_heuristic(node, problem)  # Default to a trivial solution.

def food_heuristic(node: pacai.search.food.FoodSearchNode, problem: pacai.search.food.FoodSearchProblem, **kwargs: typing.Any) -> float:
    """
    A heuristic for the FoodSearchProblem.
    """
    return pacai.search.common.null_heuristic(node, problem)
    position = node.position
    food_list = list(node.remaining_food)

    if not food_list:
        return 0

    max_dist = max(abs(position[0] - fx) + abs(position[1] - fy) for (fx, fy) in food_list)

    min_food_dist = 0
    if len(food_list) > 1:
        min_food_dist = min(
            abs(f1[0] - f2[0]) + abs(f1[1] - f2[1])
            for i, f1 in enumerate(food_list)
            for j, f2 in enumerate(food_list)
            if i < j
        )

    return max_dist + min_food_dist

    # *** Your Code Here ***
    return pacai.search.common.null_heuristic(node, problem)  # Default to a trivial solution.

class ClosestDotSearchAgent(pacai.agents.searchproblem.GreedySubproblemSearchAgent):
    """
    Search for a path to all the food by greedily searching for the next closest food again and again
    (util we have reached all the food).

    This agent is left to you to fill out.
    But make sure to take your time and think.
    The final solution is quite simple if you take your time to understand everything up until this point and leverage
    pacai.agents.searchproblem.GreedySubproblemSearchAgent and pacai.student.problem.AnyMarkerSearchProblem.
    pacai.agents.searchproblem.GreedySubproblemSearchAgent is already implemented,
    but you should take some time to understand it.
    pacai.student.problem.AnyMarkerSearchProblem (below in this file) has not yet been implemented,
    but is the quickest and easiest way to implement this class.

    Hint:
    Remember that you can call a parent class' `__init__()` method from a child class' `__init__()` method.
    (See pacai.student.problem.AnyMarkerSearchProblem for an example.)
    Child classes will generally always call their parent's `__init__()` method
    (if a child class does not implement `__init__()`, then the parent's `__init__()` is automatically called).
    This call does not need to be the first line in the method,
    and you can pass whatever you want to the parent's `__init__()`.
    """

    # *** Your Code Here ***
    def __init__(self, index, **kwargs):
        super().__init__(index=index, **kwargs)

class AnyMarkerSearchProblem(pacai.search.position.PositionSearchProblem):
    """
    A search problem for finding a path to any instance of the specified board marker (e.g., food, wall, power capsule).

    This search problem is just like the pacai.search.position.PositionSearchProblem,
    but has a different goal test, which you need to fill in below.
    You may modify the `__init__()` if you want, the other methods should be fine as-is.
    """

    def __init__(self,
            game_state: pacai.core.gamestate.GameState,
            target_marker: pacai.core.board.Marker = pacai.pacman.board.MARKER_PELLET,
            **kwargs: typing.Any) -> None:

        super().__init__(game_state, **kwargs)
        
        self.target_marker = target_marker or pacai.pacman.board.MARKER_PELLET
        self.game_state = game_state
        self.marker_positions = set(
            (pos.row, pos.col)
            for pos in game_state.board.get_marker_positions(target_marker)
        )
        # self.marker_positions = game_state.board.get_marker_positions(target_marker)
    
    def is_goal_node(self, node: pacai.search.position.PositionSearchNode) -> bool:
        return (node.position.row, node.position.col) in self.marker_positions
    
    def heuristic(self, node):
        marker_positions = self.game_state.board.get_marker_positions(self.target_marker)
        if not marker_positions:
            return 0

        row, col = node.position
        return min(abs(row - m.row) + abs(col - m.col) for m in marker_positions)
    # def heuristic(self, node: pacai.search.position.PositionSearchNode) -> float:
    #     marker_positions = self.game_state.board.get_marker_positions(self.target_marker)
        
    #     if len(marker_positions) == 0:
    #         return 0
        
    #     min_distance = float('inf')
    #     for marker_pos in marker_positions:
    #         distance = abs(node.position.row - marker_pos.row) + abs(node.position.col - marker_pos.col)
    #         min_distance = min(min_distance, distance)
        
    #     return min_distance

class ApproximateSearchAgent(pacai.core.agent.Agent):
    """
    A search agent that tries to perform an approximate search instead of an exact one.
    In other words, this agent is okay with a solution that is "good enough" and not necessarily optimal.
    """
