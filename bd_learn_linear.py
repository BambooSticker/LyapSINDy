from pyomo.environ import *
import numpy as np

def monolithic_model_linear(X, dX, 
                            theta, dtheta,
                            theta_v, dtheta_v,
                            V_descent_rate=1.,
                            c_min=-5, c_max=5, 
                            w1=0.004, w2=0.002, w3=0.0):
    """
    X: [j,i] Dataset
        - j: Size of dataset
        - i: State index

    theta: [j,k]
    dtheta: [i,j,k]
    
    """

    zero_tol = 1e-6
    x_norms = np.linalg.norm(X, ord=2, axis=1)

    m = ConcreteModel()

    # Indices
    m.J = RangeSet(0, X.shape[0]-1)
    m.Nx = RangeSet(0, X.shape[1]-1)

    m.Kf = RangeSet(0, theta.shape[1]-1)
    m.Kv = RangeSet(0, theta_v.shape[1]-1)

    m.J_pos = Set(within=m.J, initialize=[j for j, n in enumerate(x_norms) if n**2 > zero_tol])
    m.J_zero = Set(within=m.J, initialize=[j for j, n in enumerate(x_norms) if n**2 <= zero_tol])

    # Parameters
    m.theta = Param(m.J, m.Kf, initialize=lambda m, j, k: float(theta[j, k]))
    m.dtheta = Param(m.Nx, m.J, m.Kf, initialize=lambda m, i, j, k: float(dtheta[i, j, k]))
    m.theta_v = Param(m.J, m.Kv, initialize=lambda m, j, k: float(theta_v[j, k]))
    m.dtheta_v = Param(m.Nx, m.J, m.Kv, initialize=lambda m, i, j, k: float(dtheta_v[i, j, k]))

    m.c_max = Param(initialize=c_max)
    m.c_min = Param(initialize=c_min)

    m.w1 = Param(initialize=w1)
    m.w2 = Param(initialize=w2)
    m.w3 = Param(initialize=w3)

    # Variables
    m.cf = Var(m.Nx, m.Kf, bounds=(m.c_min, m.c_max))
    m.cv = Var(m.Kv, bounds=(m.c_min, m.c_max))
    m.zf = Var(m.Nx, m.Kf, domain=Binary)
    m.zv = Var(m.Kv, domain=Binary)
    m.alpha = Var(domain=NonNegativeReals)
    m.alpha.setlb(1e-5)

    m.eps_p = Var(m.Nx, m.J, domain=NonNegativeReals)
    m.eps_n = Var(m.Nx, m.J, domain=NonNegativeReals)

    # Constraints
    def stat_error_rule(m, i, j):
        return m.eps_p[i,j] - m.eps_n[i,j] == dX[j,i] - sum(m.cf[i,k]*m.theta[j,k] for k in m.Kf)
    m.stat_error_const = Constraint(m.Nx, m.J, rule=stat_error_rule)

    def lyap_convergence_rule(m, j):
        return sum(
                    sum(m.cv[k]*m.dtheta_v[i,j,k] for k in m.Kv) * \
                    sum(m.cf[i,k]*m.theta[j,k] for k in m.Kf) 
                for i in m.Nx) <= - m.alpha * x_norms[j]**2
    m.lyap_convergence_const = Constraint(m.J_pos, rule=lyap_convergence_rule)

    def lyap_pos_def_rule(m, j):
        return sum(m.cv[k]*m.theta_v[j,k] for k in m.Kv) >= V_descent_rate*x_norms[j]**2 # !!!!!! add a new parameter (we only need V(x)>0 theoretically)
    m.lyap_pos_def_const = Constraint(m.J_pos, rule=lyap_pos_def_rule)

    def lyap_zero_rule(m, j):
        return sum(m.cv[k]*m.theta_v[j,k] for k in m.Kv) <= 1e-5 # !!!!!! it was "== 0"
    m.lyap_zero_const = Constraint(m.J_zero, rule=lyap_zero_rule)

    def cf_big_m_u_rule(m, i, k):
        return m.cf[i,k] <= m.c_max * m.zf[i,k]
    m.cf_big_m_u_const = Constraint(m.Nx, m.Kf, rule=cf_big_m_u_rule)

    def cf_big_m_l_rule(m, i, k):
        return m.cf[i,k] >= m.c_min * m.zf[i,k]
    m.cf_big_m_l_const = Constraint(m.Nx, m.Kf, rule=cf_big_m_l_rule)

    def cv_big_m_u_rule(m, k):
        return m.cv[k] <= m.c_max * m.zv[k]
    m.cv_big_m_u_const = Constraint(m.Kv, rule=cv_big_m_u_rule)

    def cv_big_m_l_rule(m, k):
        return m.cv[k] >= m.c_min * m.zv[k]
    m.cv_big_m_l_const = Constraint(m.Kv, rule=cv_big_m_l_rule)

    # Objective
    m.stat_loss = Expression(expr= sum(sum(m.eps_p[i,j]+m.eps_n[i,j] for i in m.Nx) for j in m.J)/X.size)
    m.sparse_loss1 = Expression(expr= m.w1 * sum(sum(m.zf[i,k] for i in m.Nx) for k in m.Kf))
    m.sparse_loss2 = Expression(expr= m.w2 * sum(m.zv[k] for k in m.Kv))
    m.convergence_loss = Expression(expr= -m.w3 * m.alpha)

    m.dyn_lyap_learn_obj = Objective( 
        expr=m.stat_loss + m.sparse_loss1 + m.sparse_loss2 + m.convergence_loss,
        sense=minimize)

    return m