# Les importations
import numpy as np
import heapq
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# Initialiser les vitesse avec loi normale et enlever la moyenne pour éviter qu'il y ait un drift et que la moyenne des particules soit centrées en 0
# Dans la méthode 1, creer un truc qui calcule le nombre de collisiosn pour avoir la pression macroscopique , et la température
# Faire un graphe de P en fonction de T, L fixé et P en fonction de 1/V
# Pour L plus grand, il faut augmenter le nombre de pas
# Un graphe de P en fonction de N aussi. Et tout ces graphes doit etre linéaire
# Vérifier à chaque fois que Energie cinétique est cste
# Une intro sur la loi
# L'origine microscopiquede la loi (expliquer  quoi )
# Expliquer comment à partir du micro on passe au macro
# On peut en expliquant mettre les lignes de code qui étayent nos propos
# Le but de ce code (important)
# Toutes ces équations seront accompagnées par les graphes
# mettre une conclusion
# REDIGER EN LATEK en créant un compte sur OverLeaf


# Constantes et initialisation

L = 10  # Taille de la boite carrée

N = 10  # Nombre de particules

dt = 0.09  # pas de temps

# Crée un tableau de vitesses initiales aléatoires(v_x et v_y)
vitesse = np.random.normal(0, 1, size=(N, 2))


# crée un tableau de N valeurs identiques toutes égales à 0.5 (rayon de toutes les particules)
rayon = np.full(N, 0.5)

masse = np.ones(N)  # Crée un tableau de N masses égales égales à 1

dimension = 2

# Tableau des positions des particules(Toutes les valeurs initialisées à 0)
X = np.zeros((N, dimension))

# pour éviter que les particules se chevauchent à l'initialisation.
for i in range(N):
    while True:
        # Tire une position aléatoire pour la particule i de sorte qu'elle soit entièrement dans la boite
        nouvelle_position = np.random.uniform(rayon[i], L - rayon[i], size=2)

        # On suppose que cette position ne chevauche aucune particule déjà placée
        chevauchement = False

        for j in range(i):

            # si la distance entre les particules i et j est inférieure à la somme des rayons....
            if np.linalg.norm(nouvelle_position - X[j]) < 2*rayon[j]:

                chevauchement = True  # ......les deux particules se chevauchent

                break

        if not chevauchement:  # si il n'y a pas eu chevauchement.....
            # ......on enregistre la position pour la particule i
            X[i] = nouvelle_position
            break

# Arrondit toutes les positions à 3 décimales pour éviter les nombres trop longs
X = np.round(X, 3)


# Fonction de collision entre particules
def collision(i, j):
    vitesse_relative = vitesse[i] - vitesse[j]

    # Vecteur unitaire qui pointe de j vers i (c'est la direction du choc)
    centre_normalise = (X[i]-X[j])/np.linalg.norm(X[i] - X[j])

    # on projette vitesse_relative sur la direction du choc pour savoir si les particules se rapprochent ou s'éloignent
    vitesse_relative_normale = np.dot(vitesse_relative, centre_normalise)

    if vitesse_relative_normale >= 0:  # si les deux particules s'éloignent on sort de la fonction

        return

    # quantité de mouvement transmise d'une particule àl'autre
    q = -2*np.dot(vitesse_relative, centre_normalise) * \
        centre_normalise/(1/masse[i] + 1/masse[j])

    vitesse[i] = vitesse[i] + (q/masse[i])  # on recalcule les vitesses
    vitesse[j] = vitesse[j] - (q/masse[j])


# Affichage initial et calcul énergie
E = 0
for i in range(N):
    E += 1/2*masse[i]*np.linalg.norm(vitesse[i])**2
# permet de vérifier que l'énergie est conservée pendant la simulation.
print('energie cinétique initiale du système :', E)


# MÉTHODE 1 : Simulation pas-à-pas

# Varaibles pour les mesures

kB = 1.0  # Constante de Boltzmann prise égale à 1. Cela simplifie les calculs et n'affecte pas la validité des lois, car nous vérifions uniquement des relations de proportionalité. Et par souci d'uniformité des unités de mesure.

somme_impulsions = 0.0  # somme des impulsions sur le mur de droite.

# Utile plus tard pour calculer la pression sur le mur de droite. En effet à l'équilibre la pression dans toute la boite est la meme quelque soit le mur. Donc, nous prenons le mur de droite car c'est plus simple à calculer !

nb_collisions_mur = 0  # nombre de collisions avec le mur de droite

temps_total = 0.0  # Temps total de simulation

# Listes pour stocker les valeurs (pour les graphiques plus tard)
liste_temps = []  # STockera les instants t où on effectuera une mesure

liste_T = []  # Stockera les températures mesurées

liste_P = []  # Stockera les pressions mesurées

liste_E = []  # Stockera les énergies cinétiques mesurées

# Calcul de l'nergie cinétique
E_init = 0.0

for k in range(N):
    # Energie cinétique totale initiale
    E_init += 0.5 * masse[k] * (vitesse[k, 0]**2 + vitesse[k, 1]**2)

print(f"Énergie initiale du système : {E_init:.6f}")


plt.figure(figsize =(8,8))
plt.ion()


for iteration in range(100):  # Collision avec les murs

    # Met à jour toutes les positions des particules(cette ligne peut créer des chevauchements de particules)
    X = X + vitesse*dt

    temps_total += dt

    for i in range(N):
        if X[i, 0] - rayon[i] <= 0 or X[i, 0] + rayon[i] >= L:
            if X[i, 0] + rayon[i] >= L:  # pour effectuer les mesures sur le mur de droite
                impulsion = 2 * masse[i] * abs(vitesse[i, 0])
                somme_impulsions += impulsion
                nb_collisions_mur += 1
            vitesse[i, 0] *= -1

        if X[i, 1] - rayon[i] <= 0 or X[i, 1] + rayon[i] >= L:  # idem pour les murs horizontaux
            vitesse[i, 1] *= -1

        for j in range(i+1, N):  # Collision entre particules

            dX = X[i] - X[j]  # Calcule le vecteur qui va de j vers i

            # distance entre les centres des deux particules
            dist = np.linalg.norm(dX)

            dist_collision = rayon[i] + rayon[j]

            if dist > 0 and dist <= dist_collision:  # si collision détectée.....

                # On vérifie d'abord si les partiucles se chevauchent

                normale = dX / dist  # la direction du choc

                overlap = dist_collision - dist  # Calcul de combien les particules se chevauchennt

                # on décale la particule i dans la direction du vecteur "normale"
                X[i] += normale * overlap / 2

                # on décale j dans le sens inverse. Les particules ne se chevauchent donc plus, elles se touchent juste.
                X[j] -= normale * overlap / 2

                # Application du choc (les particules sont maintenant au contact)
                collision(i, j)

    if iteration % 10 == 0:
        v2_moyen = np.mean(vitesse[:, 0]**2 + vitesse[:, 1]**2)
        # Calcul de la température du système
        T = (masse[0] * v2_moyen) / (2 * kB)
        # Energie cinétique totale du système
        E = 0.5 * np.sum(masse * (vitesse[:, 0]**2 + vitesse[:, 1]**2))
        if temps_total > 0:
            # Pression totale dans la boite
            P = somme_impulsions / (temps_total * L)
        else:
            P = 0.0
        liste_temps.append(temps_total)
        liste_T.append(T)
        liste_P.append(P)
        liste_E.append(E)
        print(f"t={temps_total:.2f}s | T={T:.4f} | P={P:.4f} | E={E:.6f}")
    
    # animation de la siumulation
    plt.clf()                                      # Efface le graphique précédent
    ax = plt.gca()                                 # Récupère les axes actuels
    
    for k in range(N):                             # Dessine chaque particule
        disque = Circle((X[k,0], X[k,1]), rayon[k], fill=True, alpha=0.7, color='royalblue', edgecolor='black')
        ax.add_patch(disque)
    
    plt.scatter(X[:,0], X[:,1], s=20, color='darkblue', zorder=3)  # Petit point au centre des particules
    
    plt.xlim(0, L)                                 # Limite axe X
    plt.ylim(0, L)                                 # Limite axe Y
    ax.set_aspect("equal", adjustable="box")       # Pour que les cercles soient ronds
    plt.title(f"Simulation Gaz Parfaits - Itération {iteration}")  # Titre avec numéro d'itération
    plt.pause(0.005)  # Pause pour créer l'animation
       


# Résultats finaux

print("\n" + "="*50)
print("RÉSULTATS FINAUX - MÉTHODE 1")
print("="*50)

print(f"Temps total simulé : {temps_total:.4f} secondes")
print(f"Nombre de collisions avec le mur de droite : {nb_collisions_mur}")

if temps_total > 0:
    P_finale = somme_impulsions / (temps_total * L)
    print(f"Pression moyenne sur le mur de droite : {P_finale:.6f}")
else:
    print("Pression non calculée (temps total nul)")

print(f"Énergie initiale : {E_init:.6f}")

if liste_E:
    print(f"Énergie finale : {liste_E[-1]:.6f}")
    variation = abs(liste_E[-1] - E_init)
    print(f"Variation d'énergie : {variation:.2e}")
    if variation < 1e-10:
        print("✅ Énergie conservée (variation < 1e-10)")
    else:
        print("⚠️ Attention : l'énergie n'est pas parfaitement conservée")
else:
    print("Aucune mesure d'énergie enregistrée")
    

#Graphe de P en fonction de N, T et 1/V
def simuler(L, N,E_cible, NB_ITER =None ,dt = 0.0001, rayon = 0.1 ,masse = 1.0):
    if NB_ITER is None:
       NB_ITER = int(5000 * (L / 10) ** 2 * (15 / N))#plus L est grand, plus on itère
    #nous allons lancer une simulation et retourner la pression mesurée, ainsi que la température finale
    #L : taille du coté de la boite carré 
    #N : nombre de particules 
    #E_cible : Energie cinétique totale imposée au depart 
    #NB_ITER : nombre de pas 
    # nous llons retourner P et T 
    kb = 1.0
    rayons =  np.full(N,rayon) # constante de Boltzmann
    masses = np.ones(N)*masse #tableau masses 
    # initialisation des positions sans chevauchement
    X = np.zeros((N,2))       # tableau des positions, initialisé à zéro
    X = np.zeros((N, 2))
    for i in range(N):
        compteur = 0 # compte le nombre de tentative de placement 
        while True:
            pos = np.random.uniform(rayons[i], L - rayons[i], size=2)#tire une position aléatoire entierement à l'interieur de la boite
            ok = all(np.linalg.norm(pos - X[j]) >= 2 * rayon for j in range(i))#vérifions qu'elle ne chevauche aucune particule deja placé
            if ok:
                X[i] = pos
                break# la position est bonne 
            compteur += 1
            if compteur > 10000:   # si après 10000 essaie on a pas trouvé de place , la boite est trop petite 
                print(f"⚠️ IMPOSSIBLE de placer la particule {i} dans L={L}")
                break
            
 
    #initialisation des vitesses             
    vit = np.random.normal(0,1,size = (N,2)) #vitesses aléatoire
    vit -= vit.mean(axis =0) #supprime le drift
    E_actuelle = 0.5*masse* np.sum(vit**2) # Energie cinétique actuelle
    vit *= np.sqrt(E_cible / E_actuelle) # rescale pour atteindre exactement E_cible
    # fonction de collision elastique entre deux particules i et j
    def collision(i, j):
       vrel = vit[i] - vit[j]
       n_hat = (X[i] - X[j]) / np.linalg.norm(X[i] - X[j]) # vecteur unitaire i -> j 
       if np.dot(vrel , n_hat) >= 0 : #particule s'eloigne: rien à faire 
           return
       #quantité de mouvement échangé lors du choc élastique
       q = -2*np.dot(vrel, n_hat)*n_hat / (1/masses[i] + 1 / masses[j])
       vit[i] += q / masses[i]
       vit[j] -= q / masses[j]
       
    # boucle principake de la simulation 
    somme_impulsions = 0.0
    temps_total = 0.0
    
    for _ in range(NB_ITER):
        X += vit * dt # avance les positions d'un pas de temps 
        temps_total += dt # incrémente le temps total          
        for i in range(N):
            
            # rebond sur le mur de droite ( x = L )
            if X[i,0] + rayons[i] >= L :
                somme_impulsions += 2*masses[i] *abs(vit[i,0])
                vit[i,0] *= -1 
            # rebond sur le mur de gauche (x = 0)
            elif X[i,0] - rayons[i] <= 0:
                somme_impulsions += 2 * masses[i] * abs(vit[i, 0])
                vit[i,0] *= -1
            # rebond sur le mur du haut (y = L) 
            if X[i, 1] + rayons[i] >= L:
                somme_impulsions += 2 * masses[i] * abs(vit[i, 1])
                vit[i, 1] *= -1
            #rebond sur le mur du bas (y =0)
            elif X[i,1] - rayons[i] <= 0:
                somme_impulsions += 2 * masses[i] * abs(vit[i, 1])
                vit[i , 1] *= -1
            
            # collision entre les particules 
            
            for j in range ( i + 1, N):
                dX = X[i] - X[j] 
                dist = np.linalg.norm(dX)
                d_col = rayons[i] + rayons[j]
                
                if 0 < dist <= d_col:
                    n_hat  =  dX / dist 
                    overlap = d_col - dist
                    X[i] += n_hat * overlap /2
                    X[j] -= n_hat*overlap /2
                    collision(i,j)
                    
    #calcul des grandeur macroscopiques en fin de simulation
    P = somme_impulsions / (temps_total * 4 * L) # pression
    v2m = np.mean(vit[:, 0] ** 2 + vit[:,1] ** 2)# vitesse quadratique moyenne.
    T = (masse* v2m) / (2 * kb) #température
    
    return P,T

#GRAPHE 1 : P en fonction de 1/V (N et T fixés)
print("=" * 55)
print("GRAPHE 1 : P = f(1/V) - N et T fixés")
print("="* 55)
N_fixe = 15 #nombre de particule
E_fixe = 20.0 # energie cinétique fixés donc T fixés
kb = 1.0

liste_L_V = [6,8,10,12,15,18] # pour les differentes tailles de boite on prends differents volumes 
liste_p_V = [] # on stockera les pressions mesurées
liste_invV = [] # on stockera les 1/V 
# la simulation est aléatoire , les positions et les vitesses initiales sont tirées au hasard
#donc deux runs aves les mmêmes paramètres(meme L, meme , N meme E) donnent des pressions 
#légèrement différentes. un seul run peut donc donner un point aberrant par malchance 
#pour corriger ca, on lance NB_RUNS simulations pour chaque point et on moyenne les pressions obtenues
# les fluctuations se compensent et le resultat est bien plus stable.
for L in  liste_L_V:
    NB_RUNS = 5 # nombres de simulations qu'on va lancer pour ce L
    pressions = [] # liste qui va stocker les 5 pressions mesurées 
    for _ in range(NB_RUNS): #on lances les 5 simulations
        P,T= simuler(L=L, N=N_fixe, E_cible=E_fixe) # une simulation 
        pressions.append(P) # on stock la pression obtenue
    P_moyen =np.mean(pressions) # on calcule la moyenne des 5 pressions 
    V = L **2 # on calcul le volume 
    liste_p_V.append(P_moyen) # on stock la pression moyenne 
    liste_invV.append(1 / V) # on stock 1/V 
    print(f"L={L:4} V={V:5} 1/V={1/V :.6f} P={P_moyen:.5f} T={T:.3f}")
    '''
    P,T = simuler(L=L , N = N_fixe,E_cible=E_fixe) #lance la simulation pour ce L 
    V = L**2
    liste_p_V.append(P)
    liste_invV.append(1/V)
    print(f"L={L:4} V={V:5} 1/V={1/V:.6f} P={P:.5f} T={T:.3f}")
#droite théorique de P en fonctyion de 1/V'''
T_theo = E_fixe / (N_fixe * kb)  # temperature théorique à partir de  E = N·kB·T
pente_theo_V = N_fixe * kb * T_theo
X_fit = np.linspace(0,max(liste_invV) * 1.15 ,200)

plt.figure(figsize = (7,5))
plt.plot(liste_invV, liste_p_V, 'o', color = 'steelblue',markersize = 8 , label = 'simulation')
plt.plot(X_fit, pente_theo_V * X_fit, '--', color ='tomato', label = f'Théorie  P = NkT/V (pente = {pente_theo_V:.2f})')
plt.xlabel('1/V (= 1/L²)')
plt.ylabel('pression P')
plt.title(f'P en fonction de 1/V\n(N = {N_fixe}, E = {E_fixe})')
plt.legend()
plt.grid(True, linestyle = '--',alpha = 0.5)
plt.show()
print()    

#GRAPHE 2 : P en fonction de T (N et L fixés)

print("=" * 55)
print("GRAPHE 2 : P = f(T) - L et N fixés")
print("="* 55)
L_fixe = 12 #taille de la boite 
N_fixe_T = 20 # nombre de particules

# différentes énergies → différentes températures
# T = E /(N*kB) donc E = N*kB*T
# on choisit des T cibles puis on en déduit E_cible
liste_T_cibles = [1.0,2.0,4.0,6.0,9.0,12.0,16.0,20.0] # pour les differentes tailles de boite on prends differents volumes 
liste_p_T = [] # on stockera les pressions mesurées
liste_T_mes = [] # on stockera les températures mesurées 
# on fait les 5 sumulations comme precedement et on prends la moyenne des 5 pressions 

for T_cible in liste_T_cibles:
   E_cible = N_fixe_T*kb *T_cible # energie correspondant à cette température cible
   NB_RUNS = 5
   pressions = []
   for _ in range(NB_RUNS):
       P,T = simuler(L = L_fixe, N = N_fixe_T,E_cible=E_cible)
       pressions.append(P)
   P_moyen = np.mean(pressions)
   liste_p_T.append(P_moyen)
   liste_T_mes.append(T)
   print(f"T_cible={T_cible:5.1f} T_mesuré={T:.3f} P={P_moyen:.5f}")
   
#droite théorique P = (N*kB / V) * T  -> pente = N*kB / V
V_fixe = L_fixe ** 2 #volume de la boite 
pente_theo_T = N_fixe_T * kb / V_fixe
X_fit = np.linspace(0,max(liste_T_mes) * 1.15 ,200)

plt.figure(figsize = (7,5))
plt.plot(liste_T_mes, liste_p_T, 'o', color = 'darkorange',markersize = 8 , label = 'simulation')
plt.plot(X_fit, pente_theo_T * X_fit, '--', color ='steelblue', label = f'Théorie  P = NkT/V (pente = {pente_theo_T:.4f})')
plt.xlabel('Température  (= E / Nkb)')
plt.ylabel('pression P')
plt.title(f'P en fonction de T\n(L = {L_fixe}, N = {N_fixe_T})')
plt.legend()
plt.grid(True, linestyle = '--',alpha = 0.5)
plt.tight_layout()
plt.show()
print()



#GRAPHE 3 : P en fonction de N (T et L fixés)

print("=" * 55)
print("GRAPHE 3 : P = f(N) - L et T fixés")
print("="* 55)
L_fixe_N = 15 #taille de boite 
T_fixe = 5 # température

liste_N = [5,8,10,13,16,20,25,30] # pour les differentes nombres de particules
liste_p_N = [] # on stockera les pressions mesurées

for N in liste_N:
    E_cible = N * kb * T_fixe # énergie adapté pour garder T fixée quel que soit 
    NB_RUNS = 5
    pressions = []
    for _ in range(NB_RUNS):
        P, T = simuler(L=L_fixe_N, N=N, E_cible=E_cible)
        pressions.append(P)
    P_moyen = np.mean(pressions)
    liste_p_N.append(P_moyen)
    print(f"N={N:3} E_cible={E_cible:6.1f} T_mesuré={T:.3f} P={P_moyen:.5f}")
   
# droite théorique P = (kB*T / V) × N  → pente = kB*T / V
V_fixe_N = L_fixe_N ** 2 #volume de la boite 
pente_theo_N = T_fixe * kb / V_fixe_N
X_fit_N = np.linspace(0,max(liste_N) * 1.15 ,200)

plt.figure(figsize = (7,5))
plt.plot(liste_N, liste_p_N, 'o', color = 'seagreen',markersize = 8 , label = 'simulation')
plt.plot(X_fit_N, pente_theo_N * X_fit_N ,'--', color ='crimson', label = f'Théorie  P = NkT/V (pente = {pente_theo_N:.5f})')
plt.xlabel('Nombre de particules N')
plt.ylabel('pression P')
plt.title(f'P en fonction de N\n(L = {L_fixe_N}, T = {T_fixe})')
plt.legend()
plt.grid(True, linestyle = '--',alpha = 0.5)
plt.tight_layout()
plt.show()
print()

    
    
    
    
    
    
    
    
""""# Fonction pour MÉTHODE 2 : temps avant collision entre deux particules i et j 
def collision_time(i, j):
  
    r = X[i] - X[j] #position relative de i par rapport à j 
    
    v = vitesse[i] - vitesse[j] # vitesse relative de i par rapport à j
    
    R = rayon[i] + rayon[j]
    
    # On veut trouver t (temps) où la distance entre les deux particules est exactement R
    
    # La distance au carré après un temps t s'écrit :  distance²(t) = ||r + v*t||² = (v·v)*t² + 2*(r·v)*t + (r·r)
    
    # On veut : distance²(t) = R², donc : (v·v)*t² + 2*(r·v)*t + (r·r - R²) = 0 . Nous allons donc résoudre cette équation
    
    a = np.dot(v, v)
    
    b = 2 * np.dot(r, v)
    
    c = np.dot(r, r) - R**2
    
    discriminant = b**2 - 4*a*c
    
    if discriminant < 0:
        return None # Les particules ne se rencontrent jamais 
      
    if a == 0: #Si la vitesse relative est nulle c'-à-d si les particules vont exactement à la meme vitesse
        return -c/b if b != 0 else None
      
    t1 = (-b - np.sqrt(discriminant)) / (2*a) 
    
    t2 = (-b + np.sqrt(discriminant)) / (2*a) 
    
    # On retourne le temps (positif donc collision future) avant la prochaine collision 
    
    # Positif car si t = 0 les particules sont déjà en contact ou se chevauchent et si t < 0 la collision a déjà eu lieu 
    
    t = min(t for t in [t1, t2] if t > 0) if any(t > 0 for t in [t1, t2]) else None
    return t



# Fonction pour MÉTHODE 2 : temps avant collision avec un mur
def collision_time_mur(i):
  
    times = [] # Liste qui va stocker les temps de collision avec chaque mur (gauche, droite, bas, haut)
    
    # Collision avec le mur de gauche (x=0): 
    
    if vitesse[i, 0] < 0: # Si la particule va vers le mur de gauche
        t_left = (rayon[i] - X[i, 0]) / vitesse[i, 0] # On calcule le temps auquel il y aura collision 
        if t_left > 0:
            times.append(t_left)
            
    
    # Collision avec le mur de droite (x= L) : meme processus que précédemment 
    if vitesse[i, 0] > 0:
        t_right = (L - rayon[i] - X[i, 0]) / vitesse[i, 0]
        if t_right > 0:
            times.append(t_right)
            
    # Collision avec le mur du bas(y= 0) : 
    if vitesse[i, 1] < 0:
        t_bottom = (rayon[i] - X[i, 1]) / vitesse[i, 1]
        if t_bottom > 0:
            times.append(t_bottom)
            
    # Collision avec le mur du haut (y=L) :
    if vitesse[i, 1] > 0:
        t_top = (L - rayon[i] - X[i, 1]) / vitesse[i, 1]
        if t_top > 0:
            times.append(t_top)
            
    if times: # Si times est non vide.....
        return min(times) # On retourne la plus petite valeur c'à-d la première collision future de la particule
      
    return None # Si times est vide la particule ne touchera aucun mur 
  

# MÉTHODE 2 : initialisation de la file de priorité des évènements 
events = [] # Liste qui va contenir tous les évènements futurs (collisions entre particules ou avec les murs). Chaque évènement sera un couple (temps, (particule1, particule2))

def init_events():
    events.clear() #On vide la liste avant de la remplir
    for i in range(N):
        #Collisions avec les murs :
        t_mur = collision_time_mur(i) # Calcule le temps avant que la particule i ne touche le mur le plus proche
        
        if t_mur is not None: # Si une collision est possible....
            heapq.heappush(events, (t_mur, (i, None))) # Ajoute l'évènement dans la file
            
        #Collisions entre particules :
        for j in range(i+1, N):
            t = collision_time(i, j) #Calcule le temps avant que i et j  ne se touchent
            
            # Idem pour la collision avec le mur 
            if t is not None: 
                print(f"Collision entre particules {i} et {j} dans {t:.2f} secondes.")
                heapq.heappush(events, (t, (i, j)))
                
                
init_events()

# MÉTHODE 2 : boucle principale événementielle
NB_ITER = 15 # Nombre maximal d'itérations
INIT = False
while NB_ITER > 0:
  
    NB_ITER -= 1 #Diminue le compteur d'itérations à chaque tour
    
    if not events: #Si la liste events est vide (plus aucun évènement à venir) on sort de la boucle.
        break
      
    plt.scatter(X[:,0], X[:,1])
    
    t, (a, b) = heapq.heappop(events) #Extrait l'évènement avec le plus petit temps de la file 
    if t < 1e-10:
        continue
    for k in range(N):
      
        X[k] += vitesse[k] * t #On avance les particules jusqu'au moment de la collision
        
    if b is None: # Si collision avec un mur, on inverse la vitesse de la particule
        vitesse[a] *= -1 #erreur ca marche pas quand vitesse fait angle avec le mur 
        
    else: #Sinon, on met à jour leurs vitesses
        collision(a, b)
        
    if INIT == True:
        pass
      
    # Après avoir extrait la collision la plus proche, toutes les positions sont recalculées donc les evènements restant dans la file sont obsolètes (ils correspondent à d'anciennes positions et vitesses). Alors on vide la file des évènements obsolètes et on la remplit à nouveau avec le calcul des nouvelles collisions futures
    else:
        events.clear() 
        init_events()
        
        
        
"""
