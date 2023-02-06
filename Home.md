<img src="https://drive.google.com/uc?export=view&id=168dvrr7ayxbvsgF7wYkEer4YHEl3rp25" />


# Quick Start
Take a look at this [script](https://github.com/UoA-CARES/cares_reinforcement_learning/blob/main/examples/script.py). It demonstrates how to make use of this package, applying it to the *inverted pendulum* open ai gym environment.


# Networks
**Everything** in the `networks` sub-package have the same interface. Although not implemented in this way, the idea is depicted below:

<img src="https://drive.google.com/uc?export=view&id=1T4G39DuGM2tD5xokWGoPVhG2tVIDJxhu" />

<br>
<br>

**Note** that each algorithm network **don't necessarily** have the save fields/parameters, so be *careful* to pass the **correct** parameters during *initialisation*.

## Network Methods

### `forward(...)`
`forward(state)` – this method performs a **single pass**, through the **neural network** (the exact network dependent on the algorithm) and returns the output of the neural network.

Possible *interpretations* of this **output** could be the **action** that the agent should take, or a **probability distribution** over the *action space*; this is variant, and so keep note of this.

**Example:**
```python
# code-y stuff above this

state, _ = env.reset()

# Pass the observed state to the network and receive an action
action = network.forward(state)

new_state, reward, terminated, truncated = env.step(action)

# code-y stuff below this
```

### `learn(...)`
`learn(experience)` – this method **updates** the *neural networks* and does **not** return anything. 

As **input**, `learn` takes in **collections of experience** wrapped in a *tuple*. The collections are separated by **type**: collection of *states*, collection of *actions*, collection of *rewards*... etc.    

**Example:**

```python
states = [...]
actions = [...]
rewards = [...]
next_states = [...]
terminated = [...]

experience = (states, actions, rewards, next_states, terminated)

network.learn(experience)
```
**Note** that this is most likely **not** how you will *interact* with your **experience** – where **instead** you would be using a **memory buffer**, which this package implements, to *sample* collections of experience. But the **purpose** of this snippet is to *demonstrate how* to structure the input for the learn function.

It is **IMPORTANT** that you take a look at the docs for each network's `learn` method as **what constitutes** experience may change, along with the order in the tuple each type is.





