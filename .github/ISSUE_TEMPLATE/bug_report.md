---
name: Bug report
about: Something does not work as documented
labels: bug
---

**Command or code**
```
snap-pod save -i ... 
```

**What happened / what did you expect?**

**Data**: shape of the array (`[N, Nt]`), `dim`, flatten order (C or F), file type (.npz / .mat)

**Environment**: output of `python3 -c "import modeflow, sys; print(modeflow.__version__, sys.version)"` and your OS
