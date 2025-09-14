import numpy as np
from enum import (Enum)
import random
from math import(pow, sqrt, exp)
import matplotlib.pyplot as plt



class ACTIONS(Enum):
    Up      = 0
    Right   = 1
    Down    = 2
    Left    = 3

class POSITIONTYPE(Enum):
    Agent   = 0
    Monster = 1
    Apple   = 2

def init_grid(width,height):
    g= []
    for row in range(0,width):
        for col in range(0,height):
            g.append((row,col))
    return g
G = [] # Global state of the grid
def init_episode(G):
    lst = []
    agent = random.randint(0,len(G) - 1)
    monster = random.randint(0,len(G) - 1)
    apple = random.randint(0,len(G) - 1)
    lst[POSITIONTYPE.Agent]   = G[agent]
    lst[POSITIONTYPE.Monster] = G[monster]
    lst[POSITIONTYPE.Apple]   = G[apple]
    return lst


def is_inside_grid(s):
    # identify if a given state is inside the grid
    try:
        G.index(s)
        return True
    except ValueError:
        return False
    

def gen_states():
    s = []
    l = len(G)
    for  i in range(0,l):
        for j in range(0,l):
            for k in range(0,l):
                     s.append((i,j,k))
    return s


def update_policy(s, q, w ,P):
    a_opt = P[s]
    for a in ACTIONS:
        if q(s, a, w) > q(s, a_opt, w):
            P[s] = a

# this function interact with the enviroment and return next state and reward
def next_position(position,action):
    (row,col)  = position
    match action:
        case ACTIONS.Up:
            row = row + 1
        case ACTIONS.Right:
            col = col + 1
        case ACTIONS.Down:
            row = row - 1
        case ACTIONS.Left:
            col = col - 1
    return (row,col)


def get_position_tuple_from_index(n,index):
    if index < 0 or index >= n * n:
        raise ValueError(f"Index {index} is out of bounds for grid size {n}x{n}")
    row =  int(index / n)
    col =  index % n
    return (row,col)



# step function should not move monster
def step(s, a):
    (agent_xy, monster_xy, apple_xy) = s
    r = 0  # Default reward
    is_terminal_state = False

    # Compute agent's next position
    agent_next_pos = next_position(agent_xy, a)

    # Move monster randomly
    monster_action = ACTIONS(random.randint(0, 3))
    monster_next_pos = next_position(monster_xy, monster_action)

    # Ensure monster stays inside grid
    if not is_inside_grid(monster_next_pos):
        monster_next_pos = monster_xy

    if not is_inside_grid(agent_next_pos):
        agent_next_pos = agent_xy  
    # Check if agent is caught by the monster
    if agent_next_pos == monster_next_pos:
        r = -1
        is_terminal_state = True
        return r, (agent_next_pos, monster_next_pos, apple_xy), is_terminal_state

    # Check if agent collects an apple
    if agent_next_pos == apple_xy:
        r = 1


    return r, (agent_next_pos, monster_next_pos, apple_xy), is_terminal_state
# state = [(x_a,y_a),(x_m,y_m),(x_apple,y_apple)]
def x_s(s):
    (x_a,y_a)   = s[0]
    (x_m,y_m)   = s[1]
    (x_ap,y_ap) = s[2]
    return np.array([abs(x_a - x_ap),abs(y_a - y_ap),abs(x_a - x_m),abs(y_a - y_m)]) 

def getxy_new_apple(s):
        agent_xy, monster_xy, _ = s
            # Generate a new apple position that is not occupied
        grid_width = int(sqrt(len(G)))
        occupied = True
        while occupied:
            new_apple_xy = random.randint(0, len(G)-1)
            new_apple_xy = get_position_tuple_from_index(grid_width, new_apple_xy)
            occupied = (new_apple_xy == agent_xy) or (new_apple_xy == monster_xy)
        return new_apple_xy


def dist(p1,p2):
    (x1,y1) = p1
    (x2,y2) = p2
    return sqrt(pow(x1 - x2,2) + pow(y1 - y2,2))

# I need a function where given a state and action it returns the next state
def x_sa(s, a):
    (agent_xy, monster_xy, apple_xy) = s
    closer_to_apple   = 0
    closer_to_monster = 0
    (dx_ap,dy_ap,_,_) = x_s(s)
    f1 = 1/(dx_ap + 1)
    f2 = 1/(dy_ap + 1)
    state, _, _ = s
    agent_next_xy = next_position(state, a)
    if dist(agent_next_xy, monster_xy) < dist(agent_xy ,monster_xy):
        closer_to_monster = 1
    if dist(agent_next_xy, apple_xy) < dist(agent_xy, apple_xy):
        closer_to_apple = 1
    return np.array([f1,f2,closer_to_monster,closer_to_apple]) 


def v_hat(s, phi):
    return np.dot(phi, x_s(s))

def q_hat(s, a, w):
    r = np.dot(w, x_sa(s, a))
    return r

def p_hat(s, a, teta):
    soft_max_num = exp(q_hat(s, a, teta))
    soft_max_deno = 0
    for b in ACTIONS:
        soft_max_deno += exp(q_hat(s, b, teta))
    return soft_max_num / soft_max_deno
        

def sample_action_qp(q, w, s, epsilon):
    a_opt = None
    q_opt = float('-inf')
    for a in ACTIONS:
        if q(s, a, w) > q_opt:
            a_opt = a
            q_opt = q(s, a, w)
    weights = []
    for a in ACTIONS:
        if a == a_opt:
            weights.append(1 - epsilon + (epsilon / len(ACTIONS)))
        else:
            weights.append(epsilon / len(ACTIONS))
    return random.choices(list(ACTIONS), weights=weights, k=1)[0] 


def nsarsa(q, nb_of_episodes, T, epsilon, gamma, alfa , n):
    w = np.array([1, 1, 1, 1]) # weight vector
    sum_reward_per_episode = []
    accumulate_Q_over_episodes = [] 
    Q_per_episode = 0
    total_reward = 0
    for _ in range(nb_of_episodes):
        trajectory = []
        s = ((0,0),(3,0),(3,3))
        a = sample_action_qp(q, w, s, epsilon)
        trajectory.append((s, a))
        Tau = 0
        Rewards = [0 for _ in range(0, T + 1)]
        t = 0
        terminal = False
        while t < T and not(terminal):
            r, sp, terminal = step(s, a)
            Rewards[t + 1] = r
            ap = sample_action_qp(q, w, sp, epsilon)
            trajectory.append((sp, ap))
            if r == 1:
                new_apple_xy = getxy_new_apple(sp)
                sp = (sp[0], sp[2], new_apple_xy)
            Tau = t - n + 1 
            s = sp
            a = ap
            Gt = 0 
            total_reward += r
            if Tau >=0 :
                for k in range(Tau + 1, min(Tau + n + 1, T + 1)):
                    Gt += (gamma ** (k - Tau - 1)) * Rewards[k]
                if Tau + n < T:
                    s_tn, a_tn = trajectory[Tau]
                    Gt += (gamma ** n) * q(s_tn, a_tn, w)
                    s_tau, a_tau = trajectory[Tau]
                w = np.add(w, alfa * (Gt - q(s_tau, a_tau, w)) * x_sa(s_tau,a_tau))
            Tau += 1
            t   += 1

        sum_reward_per_episode.append(total_reward)
        for a in ACTIONS:
            Q_per_episode += q(s, a, w)
        accumulate_Q_over_episodes.append(Q_per_episode)
            

    return w, sum_reward_per_episode, accumulate_Q_over_episodes


def reinforce(p, q, nb_of_episodes, T, gamma, alfa):
    teta = np.array([0, 0, 0, 0])
    initial_state = ((0,0),(3,0),(3,3))
    rewards_per_episode = []
    total_reward = 0
    for _ in range(nb_of_episodes):
        s = initial_state
        a = sample_action_qp(q, teta, s, 0)
        trajectory = []
        Rewards = [0 for _ in range(0, T + 1)]
        for t in range(0, T):
            trajectory.append((s, a))
            r, s_new, _ = step(s, a)
            Rewards[t + 1] = r
            total_reward += r
            a = sample_action_qp(q, teta, s, 0) 
            s = s_new
        for t in range(0,T):
            (s_t, a_t) = trajectory[t]
            Gt = 0
            for k in range(t + 1, T):
                Gt += (gamma ** (k - t - 1)) * Rewards[k]
            sum_over_actions = np.array([0, 0, 0, 0])
            for b in ACTIONS:
                sum_over_actions = np.add(sum_over_actions, p(s_t, b, teta) * x_sa(s_t, b))
            teta = np.add(teta, alfa * (gamma ** t) * Gt * np.add(x_sa(s_t, a_t),sum_over_actions * -1))
        rewards_per_episode.append(total_reward)
    
    return teta, rewards_per_episode



def reinforce_baseline(p, q, nb_of_episodes, T, gamma, alfa):
    w    = np.array([1, 0, 0, 0])
    teta = np.array([1, 0, 0, 0])
    initial_state = ((0,0),(3,0),(3,3))
    s = initial_state
    a = sample_action_qp(q, teta, s, 0)
    total_reward = 0
    rewards_per_episode = []
    for _ in range(nb_of_episodes):
        Rewards = [0 for _ in range(0, T + 1)]
        s = initial_state
        trajectory = []
        for t in range(0, T):
            trajectory.append((s, a))
            r, s_new, _ = step(s, a)
            Rewards[t + 1] = r
            a = sample_action_qp(q, teta, s, 0)
            total_reward += r
            s = s_new
        for t in range(0,T):
            (s_t, a_t) = trajectory[t]
            Gt = 0
            for k in range(t + 1, T):
                Gt += (gamma ** (k - t - 1)) * Rewards[k]
            sum_over_actions = np.array([0, 0, 0, 0])
            for b in ACTIONS:
                sum_over_actions = np.add(sum_over_actions, p(s_t, b, teta) * x_sa(s_t, b))
            delta = Gt - v_hat(s_t, w)
            w    = np.add(w,    alfa * delta * x_s(s_t))
            teta = np.add(teta, alfa * (gamma ** t)  * delta * np.add(x_sa(s_t, a_t),sum_over_actions * -1))
        rewards_per_episode.append(total_reward)
    
    return teta, rewards_per_episode

def actor_critic(p, q, nb_of_episodes, T, gamma, alfa):
    w    = np.array([0, 0, 0, 0])
    teta = np.array([0, 0, 0, 0])
    initial_state = ((0,0),(3,0),(3,3))
    rewards_per_episode = []
    total_reward = 0
    for _ in range(nb_of_episodes):
        s = initial_state
        s = initial_state
        is_terminal = False
        I = 1
        t = 0
        while not(is_terminal) and t < T:
            a = sample_action_qp(q, teta, s, 0)
            r, s_next, is_terminal = step(s, a)
            total_reward += r
            delta = r + gamma * v_hat(s_next, w) - v_hat(s, w)
            w = np.add(w, alfa * delta * gamma * x_s(s))
            sum_over_actions = np.array([0, 0, 0, 0])
            for b in ACTIONS:
                sum_over_actions =  np.add(sum_over_actions, p(s, b, teta) * x_sa(s, b))
            teta = np.add(teta, alfa * I * gamma  * 
            delta * np.add(x_sa(s, a),sum_over_actions * -1))
            s = s_next
            I = gamma * I
            t += 1
      
        rewards_per_episode.append(total_reward)
    
    return teta, rewards_per_episode


P = {}
G = init_grid(5,5)

NB_EPISODES = 800
STEPS       = 100
EPSILON     = 0.17
GAMMA       = 0.9
ALFA        = 0.0000000000001
N           = 3

class Method(Enum):
    nsarsa    = 1
    reinforce = 2
    reinforce_baseline = 3
    actor_critic  = 4


for m in Method:
    # if m != Method.reinforce:
    #      continue
    if m == Method.nsarsa:
        w_nsarsa, rewards_per_episode, Q_per_episode = nsarsa(q_hat, NB_EPISODES, STEPS, EPSILON, GAMMA, ALFA, N)
        final_sarsa = np.var(rewards_per_episode[-50:])  # Mean of the last 50 rewards for SARSA
    if m == Method.reinforce:
        teta_reinforce, rewards_per_episode = reinforce(p_hat, q_hat, NB_EPISODES, STEPS, GAMMA, ALFA)
        final_reinforce = np.var(rewards_per_episode[-50:]) 
    if m == Method.reinforce_baseline:
        teta_basedline, rewards_per_episode = reinforce_baseline(p_hat, q_hat, NB_EPISODES, STEPS, GAMMA, ALFA)
        final_reinforce_baseline = np.var(rewards_per_episode[-50:]) 
    if m == Method.actor_critic:
        teta_actor, rewards_per_episode = actor_critic(p_hat, q_hat, NB_EPISODES, STEPS, GAMMA, ALFA)
        final_ac = np.var(rewards_per_episode[-50:]) 
    
 
    
    print(f"max score got by {m} is : {max(rewards_per_episode)}")
    x = np.arange(len(rewards_per_episode))
    y = np.array(rewards_per_episode)
    plt.plot(y, label=f"{m}")
    plt.yticks(range(-120,1000 + 1 , 60))
    plt.xlabel("Number of Episodes")
    plt.ylabel(f"Sum of rewards during episode over {STEPS} iterations")
    plt.grid(True)
    plt.legend()
plt.show()
print(f"Means of : Sarsa {final_sarsa}, reinforce {final_reinforce} baseline {final_reinforce_baseline}, actor: {final_ac}")






