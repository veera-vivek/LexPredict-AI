
import math
from collections import deque

# PROGRAM 1: GRAHAM SCAN AND SAT

def cross(o, a, b):
    return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])

def graham_scan(points):
    points = list(set(points))
    if len(points) < 3:
        return points

    p0 = min(points, key=lambda p: (p[1], p[0]))
    points.remove(p0)
    points.sort(key=lambda p: (math.atan2(p[1]-p0[1], p[0]-p0[0]),
                               (p[0]-p0[0])**2 + (p[1]-p0[1])**2))

    hull = [p0]

    for p in points:
        while len(hull) >= 2 and cross(hull[-2], hull[-1], p) <= 0:
            hull.pop()
        hull.append(p)

    return hull

def sat_intersection(h1, h2):
    if len(h1) < 3 or len(h2) < 3:
        return False

    for polygon in [h1, h2]:
        for i in range(len(polygon)):
            p1 = polygon[i]
            p2 = polygon[(i+1) % len(polygon)]
            axis = (-(p2[1]-p1[1]), p2[0]-p1[0])

            proj1 = [p[0]*axis[0] + p[1]*axis[1] for p in h1]
            proj2 = [p[0]*axis[0] + p[1]*axis[1] for p in h2]

            if max(proj1) < min(proj2) or max(proj2) < min(proj1):
                return False

    return True

rover = [(0, 0), (4, 0), (4, 4), (0, 4)]
obstacles = [[(5, 5), (7, 5), (7, 7), (5, 7)],
             [(2, 2), (5, 2), (5, 5), (2, 5)]]

rover_hull = graham_scan(rover)

for obstacle in obstacles:
    obstacle_hull = graham_scan(obstacle)
    if sat_intersection(rover_hull, obstacle_hull):
        print("POTENTIAL COLLISION")
    else:
        print("SAFE")

#######################################################################################################
# PROGRAM 2: FLIGHT CREW ASSIGNMENT

def bfs(residual, source, sink, parent):
    visited = [False] * len(residual)
    queue = deque([source])
    visited[source] = True

    while queue:
        u = queue.popleft()

        for v in range(len(residual)):
            if not visited[v] and residual[u][v] > 0:
                visited[v] = True
                parent[v] = u
                queue.append(v)

    return visited[sink]

def flight_crew(flights):
    n = len(flights)
    source = 2*n
    sink = 2*n+1
    size = 2*n+2

    capacity = [[0]*size for _ in range(size)]

    for i in range(n):
        capacity[source][i] = 1
        capacity[n+i][sink] = 1

    for i in range(n):
        for j in range(n):
            turnaround = flights[j][3] - flights[i][4]

            if i != j and flights[i][2] == flights[j][1] and 45 <= turnaround <= 240:
                capacity[i][n+j] = 1

    residual = [row[:] for row in capacity]
    max_flow = 0

    while True:
        parent = [-1]*size

        if not bfs(residual, source, sink, parent):
            break

        path_flow = float('inf')
        v = sink

        while v != source:
            u = parent[v]
            path_flow = min(path_flow, residual[u][v])
            v = u

        v = sink

        while v != source:
            u = parent[v]
            residual[u][v] -= path_flow
            residual[v][u] += path_flow
            v = u

        max_flow += path_flow

    successor = {}
    predecessor = {}

    for i in range(n):
        for j in range(n):
            if capacity[i][n+j] == 1 and residual[n+j][i] == 1:
                successor[i] = j
                predecessor[j] = i

    visited = set()
    crews = []

    for i in range(n):
        if i not in predecessor:
            crew = []
            current = i

            while current not in visited:
                crew.append(flights[current][0])
                visited.add(current)

                if current not in successor:
                    break

                current = successor[current]

            crews.append(crew)

    print("Maximum Connections:", max_flow)
    print("Minimum Number of Crews:", n-max_flow)
    print("Crew Sequences:", crews)

flights = [
    ("F1", "A", "B", 100, 200),
    ("F2", "B", "C", 260, 350),
    ("F3", "C", "D", 400, 500),
    ("F4", "A", "D", 150, 250)
]

flight_crew(flights)


#######################################################################################################
# PROGRAM 3: SMART CITY MAXIMUM FLOW AND MINIMUM CUT

def ford_fulkerson(graph, source, sink):
    n = len(graph)
    residual = [row[:] for row in graph]
    max_flow = 0

    while True:
        parent = [-1]*n

        if not bfs(residual, source, sink, parent):
            break

        path_flow = float('inf')
        v = sink

        while v != source:
            u = parent[v]
            path_flow = min(path_flow, residual[u][v])
            v = u

        v = sink

        while v != source:
            u = parent[v]
            residual[u][v] -= path_flow
            residual[v][u] += path_flow
            v = u

        max_flow += path_flow

    return max_flow, residual

def minimum_cut(graph, residual, source):
    n = len(graph)
    visited = [False]*n
    queue = deque([source])
    visited[source] = True

    while queue:
        u = queue.popleft()

        for v in range(n):
            if not visited[v] and residual[u][v] > 0:
                visited[v] = True
                queue.append(v)

    cut = []

    for u in range(n):
        for v in range(n):
            if visited[u] and not visited[v] and graph[u][v] > 0:
                cut.append((u, v))

    return cut

graph = [
    [0, 1000, 1000, 0, 0, 0],
    [0, 0, 0, 800, 500, 0],
    [0, 0, 0, 200, 700, 0],
    [0, 0, 0, 0, 0, 1000],
    [0, 0, 0, 0, 0, 1200],
    [0, 0, 0, 0, 0, 0]
]

source = 0
sink = 5

max_flow, residual = ford_fulkerson(graph, source, sink)
cut = minimum_cut(graph, residual, source)

print("Maximum Evacuation Flow:", max_flow)
print("Minimum Cut Edges:", cut)


#######################################################################################################
# PROGRAM 4: UNIVERSITY EXAM TIMETABLING

def build_graph(courses):
    graph = {course: set() for course in courses}
    names = list(courses.keys())

    for i in range(len(names)):
        for j in range(i+1, len(names)):
            c1 = names[i]
            c2 = names[j]

            if courses[c1] & courses[c2]:
                graph[c1].add(c2)
                graph[c2].add(c1)

    return graph

def color_graph(graph, colors, k):
    if len(colors) == len(graph):
        return True

    for vertex in graph:
        if vertex not in colors:
            break

    for c in range(1, k+1):
        if all(colors.get(neighbor) != c for neighbor in graph[vertex]):
            colors[vertex] = c

            if color_graph(graph, colors, k):
                return True

            del colors[vertex]

    return False

def chromatic_number(graph):
    for k in range(1, len(graph)+1):
        colors = {}

        if color_graph(graph, colors, k):
            return k, colors

courses = {
    "CS101": {"A", "B", "C"},
    "MA201": {"A", "D"},
    "PH105": {"B", "D"},
    "AI301": {"C", "E"},
    "DS202": {"E", "F"}
}

graph = build_graph(courses)
k, colors = chromatic_number(graph)

print("Conflict Graph:", graph)
print("Minimum Number of Time Slots:", k)
print("Course Timetable:")

for course, color in colors.items():
    print(course, ":", color)
