import numpy as np
import numba


#@jitclass(spec)    
class walker:
    def __init__(self, M, iter, n_dim, init_pos, Lbound, Hbound):
        self.M = M
        self.iter = iter
        self.n_dim = n_dim
        self.positions = np.zeros((self.M, self.n_dim, self.iter))
        self.positions[:,:,0] = init_pos
        self.r0 = self.positions.copy()
        self.steps = None
        self.R = None
        self.MSD = None
        self.boundary = np.zeros((n_dim, 2))
        self.boundary[:,0] = Lbound
        self.boundary[:,1] = Hbound
        self.Hbound_detection_counter = 0
        self.Hcollisions = np.zeros((self.M, self.n_dim, self.iter))
        #self.Lcollisions = np.zeros((self.M, self.n_dim, self.iter))
    
    @numba.jit(forceobj = True)
    def update_steps(self, decay, steps, method, OU_cond1= None, OU_cond2 = None):
        self.steps = steps

        # iterate through timestep
        for n in range(1,self.iter):
            # choice of method 'EM' is Euler-Maruyama, 'OU' is Ornstein-Uhlenbeck
            if method=="EM":
                self.positions[:,:,n] = (1-decay) * self.positions[:,:,n-1] + self.steps[:,:,n]
            elif method=="OU":
                alpha = self.positions[:,:,n-1] * np.exp(-OU_cond1)
                beta = OU_cond2 * (1 - np.exp(-2 * OU_cond1))
                self.positions[:,:,n] = alpha + np.sqrt(beta) * self.steps[:,:,n]

            # boundary collision detection for all dimensions
            for dim in range(np.shape(self.positions)[1]):
                self.boundary_collision_detection(dim, n)


    def boundary_collision_detection(self, dim, n):
        # collision detection to boundary
        H_mask = np.where(self.positions[:,dim,n] >= self.boundary[dim,1], True, False)
        L_mask = np.where(self.positions[:,dim,n] <= self.boundary[dim,0], True, False)
        
        # save detected collisins
        self.Hcollisions[:,dim,n] = H_mask
        #self.Lcollisions[:,dim,n] = L_mask
        
        # count the number of detections
        self.Hbound_detection_counter = self.Hbound_detection_counter + H_mask.sum()

        # update the position based on the rule of detection
        self.positions[:,dim,n][H_mask] = 0
        self.positions[:,dim,n][L_mask] = np.abs(self.positions[:,dim,n])[L_mask]

    
    #def update_parameters(self):
    #    self.R = np.linalg.norm(self.positions - self.r0, axis=1)
    #    self.MSD = np.mean(np.linalg.norm(self.positions - self.r0, axis=1)**2, axis=0)

    # save the positions to Ovito based format
    def save_ovito(self, file_name, timestep):
        file_name.write("ITEM: TIMESTEP \n")
        file_name.write("%i \n" % timestep)
        file_name.write("ITEM: NUMBER OF ATOMS \n")
        file_name.write("%i \n" % self.M)
        file_name.write("ITEM: BOX BOUNDS \n")
        file_name.write("%e %e xlo xhi \n" % (self.boundary[0,0], self.boundary[0,1]))
        file_name.write("%e %e xlo xhi \n" % (self.boundary[0,0], self.boundary[0,1]))
        file_name.write("%e %e xlo xhi \n" % (0,1))
        file_name.write("ITEM: ATOMS id type x y z \n")
    
        for i in range(0, self.M):
            x = self.positions[i, 0, timestep]
            y = self.positions[i, 1, timestep]
            z = 0.5
            file_name.write("%i %i %e %e %e\n" % (i, 1, x, y, z))


    def save_stochastic_displacement_vector(self, file_name, timestep):
        file_name.write("ITEM: TIMESTEP \n")
        file_name.write("%i \n" % timestep)
        file_name.write("ITEM: STOCHASTIC DISPLACEMENT VECTOR \n")
        file_name.write("X Y \n")

        for i in range(0, self.M):
            x = self.steps[i,0,timestep]
            y = self.steps[i,1,timestep]
            file_name.write("%e %e \n" % (x, y))
