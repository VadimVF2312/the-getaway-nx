"""Shows a PS2_VU_SNAP file: the program's disassembly, its input and the packets it kicked."""
import struct,sys
b=open(sys.argv[1],'rb').read(); entry,top,itop,rs=struct.unpack_from('<4I',b)
if len(sys.argv)>2: entry=int(sys.argv[2],16)
code=b[16:16+16384]; mem0=b[16400:32784]; mem1=b[32784:49168]; r0=b[49168:49168+rs]; r1=b[49168+rs:49168+2*rs]
def D(d): return ''.join(c for i,c in enumerate('xyzw') if d&(8>>i))
U1={0:'ADDbc',1:'SUBbc',2:'MADDbc',3:'MSUBbc',4:'MAXbc',5:'MINIbc',6:'MULbc'}
def upper(w):
    f=w&63;d=D(w>>21&15);t,s,e=w>>16&31,w>>11&31,w>>6&31
    if f<0x1c: return f'{U1[f>>2][:-2]}{"xyzw"[f&3]}.{d} f{e},f{s},f{t}'
    n={0x1c:'MULq',0x1d:'MAXi',0x1e:'MULi',0x1f:'MINIi',0x20:'ADDq',0x21:'MADDq',0x22:'ADDi',0x23:'MADDi',0x24:'SUBq',0x25:'MSUBq',0x26:'SUBi',0x27:'MSUBi',0x28:'ADD',0x29:'MADD',0x2a:'MUL',0x2b:'MAX',0x2c:'SUB',0x2d:'MSUB',0x2e:'OPMSUB',0x2f:'MINI'}
    if f in n: return f'{n[f]}.{d} f{e},f{s},f{t}'
    x=(w>>6&31)*4+(f&3)
    g={16:'ITOF0',17:'ITOF4',18:'ITOF12',19:'ITOF15',20:'FTOI0',21:'FTOI4',22:'FTOI12',23:'FTOI15',28:'MULAq',29:'ABS',30:'MULAi',31:'CLIP',32:'ADDAq',33:'MADDAq',34:'ADDAi',35:'MADDAi',36:'SUBAq',37:'MSUBAq',38:'SUBAi',39:'MSUBAi',40:'ADDA',41:'MADDA',42:'MULA',44:'SUBA',45:'MSUBA',46:'OPMULA',47:'NOP'}
    if x==47: return 'nop'
    if x in g: return f'{g[x]}.{d} f{t},f{s}'
    a={0:'ADDA',1:'SUBA',2:'MADDA',3:'MSUBA',6:'MULA'}
    return f'{a.get(x>>2,"?%x"%x)}{"xyzw"[x&3]}.{d} acc,f{s},f{t}'
def lower(w,pc):
    d=D(w>>21&15);t,s,e=w>>16&31,w>>11&31,w>>6&31;i=((w&0x7ff)^0x400)-0x400;tg=(pc+8+i*8)&16383;o=w>>25
    if w in(0x8000033c,): return ''
    if o==0x40:
        f=w&63
        if f<0x3c: return {0x30:f'IADD v{e},v{s},v{t}',0x31:f'ISUB v{e},v{s},v{t}',0x32:f'IADDI v{t},v{s},{(e^16)-16}',0x34:f'IAND v{e},v{s},v{t}',0x35:f'IOR v{e},v{s},v{t}'}.get(f,'?')
        x=(w>>6&31)*4+(f&3);fs,ft='xyzw'[w>>21&3],'xyzw'[w>>23&3]
        return {0x30:f'MOVE.{d} f{t},f{s}',0x31:f'MR32.{d} f{t},f{s}',0x34:f'LQI.{d} f{t},(v{s}++)',0x35:f'SQI.{d} f{s},(v{t}++)',0x36:f'LQD.{d} f{t},(--v{s})',0x37:f'SQD.{d} f{s},(--v{t})',0x38:f'DIV f{s}{fs},f{t}{ft}',0x39:f'SQRT f{t}{ft}',0x3a:f'RSQRT f{s}{fs},f{t}{ft}',0x3b:'WAITQ',0x3c:f'MTIR v{t},f{s}{fs}',0x3d:f'MFIR.{d} f{t},v{s}',0x3e:f'ILWR.{d} v{t},(v{s})',0x3f:f'ISWR.{d} v{t},(v{s})',0x64:f'MFP.{d} f{t}',0x68:f'XTOP v{t}',0x69:f'XITOP v{t}',0x6c:f'XGKICK v{s}',0x7b:'WAITP'}.get(x,'special%x f%d'%(x,s))
    im15=(w>>10&0x7800)|(w&0x7ff)
    return {0:f'LQ.{d} f{t},{i}(v{s})',1:f'SQ.{d} f{s},{i}(v{t})',4:f'ILW.{d} v{t},{i}(v{s})',5:f'ISW.{d} v{t},{i}(v{s})',8:f'IADDIU v{t},v{s},{im15:#x}',9:f'ISUBIU v{t},v{s},{im15:#x}',0x10:f'FCEQ {w&0xffffff:#x}',0x11:f'FCSET {w&0xffffff:#x}',0x12:f'FCAND {w&0xffffff:#x}',0x13:f'FCOR {w&0xffffff:#x}',0x14:'FSEQ',0x15:'FSSET',0x16:f'FSAND v{t},{im15:#x}',0x17:'FSOR',0x18:f'FMEQ v{t},v{s}',0x1a:f'FMAND v{t},v{s}',0x1b:f'FMOR v{t},v{s}',0x1c:f'FCGET v{t}',0x20:f'B {tg:04X}',0x21:f'BAL v{t},{tg:04X}',0x24:f'JR v{s}',0x25:f'JALR v{t},v{s}',0x28:f'IBEQ v{t},v{s},{tg:04X}',0x29:f'IBNE v{t},v{s},{tg:04X}',0x2c:f'IBLTZ v{s},{tg:04X}',0x2d:f'IBGTZ v{s},{tg:04X}',0x2e:f'IBLEZ v{s},{tg:04X}',0x2f:f'IBGEZ v{s},{tg:04X}'}.get(o,'?%08x'%w)
seen=set();work=[entry]
while work:
    pc=work.pop();end=0;br=0
    while pc not in seen:
        seen.add(pc);lo,hi=struct.unpack_from('<2I',code,pc);nx=(pc+8)&16383
        if not hi>>31 and lo>>25 in(0x20,0x21,0x28,0x29,0x2c,0x2d,0x2e,0x2f): work.append((pc+8+((((lo&0x7ff)^0x400)-0x400)*8))&16383)
        if br: break
        if end: break
        end=hi>>30&1
        br=not hi>>31 and lo>>25 in(0x20,0x24)
        pc=nx
prev=None
for pc in sorted(seen):
    if prev is not None and pc!=prev+8: print('  --')
    prev=pc;lo,hi=struct.unpack_from('<2I',code,pc)
    print(f'{pc:04X}{"E" if hi>>30&1 else " "} {upper(hi):28s} ',('LOI %g'%struct.unpack('<f',struct.pack('<I',lo))) if hi>>31 else lower(lo,pc))
def q(m,a): return struct.unpack_from('<4I',m,(a&1023)*16),struct.unpack_from('<4f',m,(a&1023)*16)
print('entry %04X top %d itop %d vi'%(entry,top,itop),struct.unpack_from('<16H',r0,33*16))
def show(name,m,a,n):
    print(name)
    for k in range(a,a+n): i,f=q(m,k);print('%4d'%(k&1023),' '.join('%08X'%v for v in i),' '.join('%11.4g'%v for v in f))
if len(sys.argv)>2: sys.exit()
print('vertices the program reads: index, xyz2, reject, facing')
used=set()
for k in range(itop,itop+80):
    i,_=q(mem0,k);used|=set(i[:3])
    if i[3]: break
for v in sorted(used):
    if v>140: continue
    a,_=q(mem0,20+2*v);c,_=q(mem0,21+2*v);print('%3d x %7.1f y %7.1f z %08X reject %X facing %X  stq %s'%(v,(c[0]&0xffff)/16-1728,(c[0]>>16)/16-1824,c[1],c[2],c[3],' '.join('%08X'%x for x in a)))
show('low constants',mem0,0,40);show('input at top',mem0,top,40);show('input at itop',mem0,itop,12)
