import Fourier.FmmLaneLoader

/-!
# Compiling a sampler layer against the installed Cauchy dictionary

The embedding of the retained data can be arbitrary. Lane positions
are private to each request. The only binding condition is equality of
the retained classical bits to the computed mass-tape output.
-/

namespace Fourier.Fmm.Catalog
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic FiniteExterior
open Rect Integer.MassCircuit Shared

variable {a : Plan} {m n h k g w : ℕ} {T : Type*}
    (C : Catalog a m 0 h) (E : LaneMap T n m k) (r : Route n a.d g)

def request (small : k ≤ 2^(h+1)) : Fin k ↪ Fin (2^(h+1)) :=
  ⟨Fin.castLE small,fun _ _ e => Fin.ext (congrArg (@Fin.val (2^(h+1))) e)⟩

def ref (u : Fin (2^(h+1))) (j : Fin n) : Fin m :=
  if e : u.val < k then E.slot (⟨u,e⟩,j) else C.z

def layer (side : Bool) (small : k ≤ 2^(h+1)) :
    Layer m (C.batch.size (2^(h+1))) k (h+1) a.d a.R g where
  bank := C.bank side (fun i => C.ref E i ∘ r.source) (fun i => C.ref E i ∘ r.partner)
  side := side
  addr i := lift C.ge ∘ (C.ref E i ∘ r.addr)
  request := request small
  enabled i := lift C.ge (E.slot (i,r.enabled))

theorem compiled_read (x : Bits m) (j : Fin m) :
    C.compiled.tape.values x (lift C.ge j) = x j := by
  refine (C.keeps.use C.ge x j).trans ?_
  have e : C.P = .nil := by cases C.P; rfl
  rw [e]; rfl

theorem for_lane (side : Bool) (small : k ≤ 2^(h+1)) (t : T) (z : Fin k → Bits n) (i : Fin k) :
    let A := C.layer E r side small
    A.bank.record A.addr (E.encode (t,z)) (A.request i) (A.enabled i) = r.command (z i) := by
  have e (j : Fin n) :
      C.compiled.tape.values (E.encode (t,z)) (lift C.ge (C.ref E (request small i) j)) =
        z i j := by
    rw [C.compiled_read]
    simp [ref,request,E.read]
  exact congrArg₂ (fun (v : ℕ × Bits (a.d+1)) (w : Bits (a.d+1) × Bool) =>
      (⟨v.1,v.2,w.1,w.2⟩ : Command a.d))
    (congrArg₂ Prod.mk (congrArg Compare.value (funext fun p => e (r.addr p)))
      (funext fun p => e (r.source p)))
    (congrArg₂ Prod.mk (funext fun p => e (r.partner p))
      ((C.compiled_read _ (E.slot (i,r.enabled))).trans (E.read _ _ _ _)))

structure Fixed (x y : Bits m) : Prop where
  xz : C.P.values x C.z = false
  xo : C.P.values x C.one = true
  yz : C.P.values y C.z = false
  yo : C.P.values y C.one = true
  coord : ∀ i, read C.P (C.coord i) x = read C.P (C.coord i) y
  sign : ∀ i, C.P.values x (C.sign i) = C.P.values y (C.sign i)
  weight : ∀ i, read C.P (C.mass i) x = read C.P (C.mass i) y

variable {C} {x y : Bits m} (F : C.Fixed x y)
include F
theorem Fixed.label_same (j : Fin (2^(h+1))) :
    C.compiled.tape.values x ∘ C.label j = C.compiled.tape.values y ∘ C.label j := by
  by_cases lt : j.val < 2^h
  · let i : Fin (2^h) := ⟨j,lt⟩
    rw [show j = raw h i from Fin.ext rfl,C.source x F.xz,C.source y F.yz,F.coord]
  · have e : C.label j = C.label (star h) := by
      rw [label,dif_neg lt,label,dif_neg (show ¬ (star h).val < 2^h from lt_irrefl _)]
    rw [e,C.star_label x F.xz F.xo,C.star_label y F.yz F.yo]

theorem Fixed.amount_same (side : Bool) (j : Fin (2^(h+1))) :
    read C.compiled.tape (C.amount side j) x = read C.compiled.tape (C.amount side j) y := by
  by_cases lt : j.val < 2^h
  · let i : Fin (2^h) := ⟨j,lt⟩
    rw [show j = raw h i from Fin.ext rfl,C.ordinary x F.xz,C.ordinary y F.yz,F.sign,F.weight]
  · by_cases e : side = true ∨ j ≠ star h
    · rw [C.padding x F.xz _ _ (not_lt.mp lt) e,C.padding y F.yz _ _ (not_lt.mp lt) e]
    · push Not at e
      rw [Bool.eq_false_iff.mpr e.1,e.2,C.star_weight x F.xz F.xo,C.star_weight y F.yz F.yo]

omit F in
theorem represents (side : Bool) (small : k ≤ 2^(h+1))
    (fixed : ∀ t z, C.Fixed (E.encode (t,z)) (E.encode (t,fun _ _ => false))) :
    (C.layer E r side small).Represents E r
      (fun t => (C.layer E r side small).bank.dictionary (E.encode (t,fun _ _ => false))) := by
  constructor
  · intro t z; exact (C.keeps.use C.ge _ _).trans (fixed t z).xz
  · intro t z; exact (C.keeps.use C.ge _ _).trans (fixed t z).xo
  · intro t z
    exact congrArg₂ Dictionary.mk (funext (fixed t z).label_same)
      (funext ((fixed t z).amount_same side))
  · exact C.for_lane E r side small

omit F in
theorem same_install {N l : ℕ} {I : Input a N l} {e : Fin (wires I h) ↪ Fin m}
    {s : Bits N} (one : I.tape.values s I.one = true) (zero : I.tape.values s I.z = false)
    (hx : x ∘ e = ready I h s) (hy : y ∘ e = ready I h s) :
    (fields I h e).Fixed x y := by
  refine ⟨(old_eq hx _).trans zero,(old_eq hx _).trans one,
    (old_eq hy _).trans zero,(old_eq hy _).trans one,?_,?_,?_⟩
  · intro i
    exact congrArg Compare.value (funext fun j =>
      (old_eq hx (I.coord i j)).trans (old_eq hy _).symm)
  · intro i; exact (old_eq hx _).trans (old_eq hy _).symm
  · intro i; exact (mass_eq hx i).trans (mass_eq hy i).symm

end Fourier.Fmm.Catalog
