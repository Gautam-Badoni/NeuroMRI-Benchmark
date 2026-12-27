# Trainable weights, and dense forward MACs for one 224-square image.
d=768
vit=(16*16*3+1)*d+198*d+12*(12*d*d+13*d)+2*d
v=196*16*16*3*d+12*(197*12*d*d+2*197**2*d)
cnn=96*(4*4*3+1+2)+2*d
c=56**2*96*4*4*3
for a,b,r in [(96,56,3),(192,28,3),(384,14,9),(768,7,3)]:
 if a>96:
  cnn+=a+(4*(a//2)+1)*a
  c+=b*b*4*(a//2)*a
 cnn+=r*(50*a+2*a+8*a*a+5*a+a)
 c+=r*b*b*(49*a+8*a*a)
head=4*d+(2*d+1)*384+768+3850
h=2*d*384+3840
cb=2*d*48+98
m=4*d*48+49*98
print(vit,cnn,head,cb,vit+cnn+head+cb,2*(v+c+h+m)/1e9)
