"""Draw the current study workflow using the original notebook's three-stage layout."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT=Path(__file__).parent/'figures'
OUT.mkdir(exist_ok=True)
fig,ax=plt.subplots(figsize=(11,8))
ax.set(xlim=(0,11),ylim=(0,8));ax.axis('off')
colors=['#e8f3f8','#e9f5ee','#f1eefa']
def box(x,y,title,body,color):
 ax.add_patch(FancyBboxPatch((x,y),3.15,1.15,boxstyle='round,pad=0.03',facecolor=color,edgecolor='#6a7d8b',lw=1))
 ax.text(x+1.575,y+.87,title,ha='center',va='center',fontsize=11,weight='bold')
 ax.text(x+1.575,y+.40,body,ha='center',va='center',fontsize=10,linespacing=1.4)
def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=13,color='#536675',lw=1.4))
rows=[
 ('Generate case curves',6.2,[('Prior draws','Recovery rate '+r'$\alpha$'+'\nLog-Brownian '+r'$\beta(t)$'),('SIR simulator','120 days\nDaily new infections'),('Reported cases',r'$\rho=0.10,\quad\kappa=10$'+'\nNegative-binomial counts')]),
 ('Train the inference network',3.6,[('Case curve','Temporal and global\nfeatures from counts'),('Joint posterior','Attention encoder\nDraw '+r'$\alpha$'+' and '+r'$\beta(t)$'),('SIR likelihood','Evaluate latent draws\nagainst observed counts')]),
 ('Infer parameters and evaluate',.65,[('New case curve','Apply the\ntrained encoder'),('Posterior summaries',r'$\alpha,\quad\beta(t),\quad R(t)=\beta(t)/\alpha$'+'\nMeans and 90% intervals'),('Evaluation','Parameter recovery\nCoverage and shape tests')])]
for title,y,cells in rows:
 ax.text(.2,y+1.5,title,fontsize=14,weight='bold',va='center')
 for i,(t,b) in enumerate(cells):box(.2+3.65*i,y,t,b,colors[i])
 for i in range(2):arrow((3.4+3.65*i,y+.58),(3.8+3.65*i,y+.58))
ax.plot([9.08,9.08,5.43,5.43],[3.57,2.9,2.9,3.34],color='#536675',lw=1.4)
arrow((5.43,3.3),(5.43,3.58))
ax.text(7.25,2.55,'Wake update of encoder',ha='center',fontsize=10)
fig.subplots_adjust(left=.02,right=.98,top=.98,bottom=.02)
fig.savefig(OUT/'current_study_workflow.png',dpi=240,facecolor='white')
fig.savefig(OUT/'current_study_workflow.pdf',facecolor='white')
