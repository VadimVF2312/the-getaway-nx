# The game's vector unit programs are pieces of its executable, loaded at run time. vu_programs.txt says which pieces
# make up each program that was met while playing, so they can be put together from anyone's own disc.
#   restore <executable> <folder>    write the programs vurecomp reads
#   describe <executable> <folder>   print the table for programs recorded with PS2_VU_RECORD=<folder>
import os
import sys

TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vu_programs.txt')
SIZES = {'.bin': 16384, '.vu0': 4096}


def restore(elf, folder):
    os.makedirs(folder, exist_ok=True)
    count = 0
    with open(TABLE) as table:
        for line in table:
            parts = line.split('#')[0].split()
            if not parts:
                continue
            code = bytearray(SIZES[os.path.splitext(parts[0])[1]])
            for piece in parts[1:]:
                to, at, size = (int(v, 16) for v in piece.split(':'))
                if at + size > len(elf) or to + size > len(code):
                    sys.exit('%s: a piece lies outside the executable' % parts[0])
                code[to:to + size] = elf[at:at + size]
            with open(os.path.join(folder, parts[0]), 'wb') as out:
                out.write(code)
            count += 1
    print('%d vector unit programs' % count)


def describe(elf, folder):
    places = {}
    for at in range(0, len(elf) - 15, 4):
        places.setdefault(elf[at:at + 16], []).append(at)
    places.pop(bytes(16), None)
    print('# program, then its pieces: place in the program : offset in SCUS_971.33 : size, all hexadecimal')
    for name in sorted(os.listdir(folder)):
        if os.path.splitext(name)[1] not in SIZES:
            continue
        with open(os.path.join(folder, name), 'rb') as f:
            code = f.read()
        pieces, i = [], 0
        while i < len(code):
            best = (0, 0)
            for at in places.get(code[i:i + 16], []):
                size = 16
                while i + size < len(code) and at + size < len(elf) and code[i + size] == elf[at + size]:
                    size += 1
                best = max(best, (size & ~7, at))
            if best[0]:
                pieces.append('%x:%x:%x' % (i, best[1], best[0]))
                i += best[0]
            elif any(code[i:i + 8]):
                sys.exit('%s: the code at %x is not in the executable' % (name, i))
            else:
                i += 8
        print(' '.join([name] + pieces))


if len(sys.argv) != 4 or sys.argv[1] not in ('restore', 'describe'):
    sys.exit('usage: vu_programs.py restore|describe <executable> <folder>')
with open(sys.argv[2], 'rb') as f:
    (restore if sys.argv[1] == 'restore' else describe)(f.read(), sys.argv[3])
