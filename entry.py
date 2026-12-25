import sys, json
import numpy as np
import networkx as nx
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path

data = json.load(open(sys.argv[1]))
pop = np.array(data['people'], float)
P, w = pop[:, :2], pop[:, 2]
A, ids = np.unique(np.array(data['peaks'], float), axis=0, return_inverse=True)
n = len(A)
D = cdist(A, A)
G = nx.from_numpy_array(minimum_spanning_tree(D).toarray())
I, J = np.triu_indices(n, 1)
L = D[I, J]
T = shortest_path(nx.to_numpy_array(G), directed=False)
for _ in range(3*n):
    if np.mean(T[I, J]/L) <= 1.185 or not len(L):
        break
    candidates = np.where(T[I, J] > 1.12*L)[0]
    best, choice = 0, None
    for k in candidates:
        a, b = I[k], J[k]
        U = T[:, a, None] + L[k] + T[b, :]
        V = np.minimum(T, np.minimum(U, U.T))
        gain = np.sum((T[I, J]-V[I, J])/L) / L[k]**0.87
        if gain > best:
            best, choice = gain, (a, b, V)
    if choice is None:
        break
    a, b, T = choice
    G.add_edge(a, b, weight=D[a, b])

for _ in range(n):
    bridges = list(nx.bridges(G))
    if not bridges:
        break
    benefit = np.zeros(len(L))
    for a, b in bridges:
        G.remove_edge(a, b)
        side = np.zeros(n, bool)
        side[list(nx.node_connected_component(G, a))] = True
        benefit += D[a, b]*(side[I] != side[J])
        G.add_edge(a, b, weight=D[a, b])
    if sum(D[a, b] for a, b in bridges) < .035*G.size(weight='weight'):
        break
    benefit[T[I, J] <= L+1e-8] = 0
    k = np.argmax(benefit/L**1.15)
    if benefit[k] == 0:
        break
    a, b = I[k], J[k]
    G.add_edge(a, b, weight=L[k])
    U = T[:, a, None]+L[k]+T[b, :]
    T = np.minimum(T, np.minimum(U, U.T))

nodes, links = A.tolist(), []
def add(a, p, b=None):
    x = np.array(nodes[a])
    m = max(1, int(np.ceil(np.linalg.norm(p-x)/.72)))
    for j in range(1, m+1):
        q = b if j == m and b is not None else len(nodes)
        if q == len(nodes):
            nodes.append((x+(p-x)*j/m).tolist())
        links.append([int(a), int(q)])
        a = q
for a, b in G.edges:
    add(a, A[b], b)
tree = cKDTree(P)
def covered(x, y):
    v = y-x
    r = np.linalg.norm(v)
    ix = np.array(tree.query_ball_point((x+y)/2, 1+r/2), dtype=int)
    z = P[ix]-x
    t = np.clip(z@v/max(r*r, 1e-15), 0, 1)
    return ix[np.sum((z-t[:, None]*v)**2, axis=1) <= .999999]
total = w.sum()
for a, b in links:
    w[covered(np.array(nodes[a]), np.array(nodes[b]))] = 0
target = np.clip(.735+.025*np.log(total/3e6), .73, .79)
for _ in range(550):
    if w.sum() <= (1-target)*total:
        break
    X = np.array(nodes)
    d, near = cKDTree(X).query(P)
    rank = w/(.45+np.maximum(d-.96, 0))
    best, move = 0, None
    for i in np.argsort(-rank)[:220]:
        if w[i] <= 0 or d[i] < 1e-8:
            continue
        a = near[i]
        x = X[a]
        for s in (.985, .28):
            y = P[i]+(x-P[i])*min(s/d[i], .98)
            ix = covered(x, y)
            score = w[ix].sum()/(np.linalg.norm(y-x)+.32)
            if score > best:
                best, move = score, (a, y, ix)
    if move is None:
        break
    a, y, ix = move
    add(a, y)
    w[ix] = 0
json.dump(dict(nodes=nodes, links=links, peaks=ids.ravel().tolist()), open(sys.argv[2], 'w'))