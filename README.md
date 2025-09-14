# Monster Gridworld – Reinforcement Learning Project

This project explores **Reinforcement Learning (RL)** through a custom gridworld environment where an agent learns to collect apples while avoiding a randomly moving monster.

## Environment
- Grid size: 10x10
- Components: agent, monster, apples
- Episode termination: agent caught by monster or 200 steps
- Rewards: +1 (apple), -1 (monster), 0 (otherwise)

## Implemented Methods
- Semi-gradient n-step SARSA (n = 1, 2, 3)
- REINFORCE
- REINFORCE with baseline
- One-step Actor-Critic

## Technical Highlights
- Linear function approximation for value and action-value functions
- Softmax policy parameterization
- Feature-based state representation
- Learning curves to compare RL methods
