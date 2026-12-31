import Fourier.StaircaseCauchyLoader

/-!
# Arming the occupied lanes without touching dummies

The guard loader already checks the source and the root. One negation
and one conjunction on each loaded value turn those tests into a mask
for the enable bits, conditional on the lane's execution tag.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Fmm.Rect Fmm FiniteExterior
open Fmm.Square.Pulse (atLabel)

namespace Arm
variable {m c k n q : ℕ} {T : Type} (L : Loader m c k 1)
    (exec : Fin k ↪ Fin m) (j : Fin k)

def bit {l : ℕ} (Q : Program m l) (u : Fin m) (v : Fin (m+l)) : Program m (l+2) :=
  (Q.snoc (.neg v)).snoc (.and (u.castAdd (l+1)) (Fin.last (m+l)))

theorem keep {l : ℕ} (Q : Program m l) (u : Fin m) (v : Fin (m+l)) :
    Keeps Q (bit Q u v) :=
  (keeps_snoc Q _).trans (keeps_snoc _ _) (Nat.le_succ _)

theorem value {l : ℕ} (Q : Program m l) (u : Fin m) (v : Fin (m+l)) (x : Bits m) :
    (bit Q u v).values x (Fin.last (m+(l+1))) = (x u && !(Q.values x v)) := by
  rw [bit,Program.values_new,Op.read,Compare.input_value,Program.values_new,Op.read]

def table : Arithmetic.Batch Unit m c where
  endAt _ l := l+2
  ge _ _ := Nat.le_add_right _ _
  make i l e Q :=
    let t := if hi : i < k then (⟨i,hi⟩ : Fin k) else j
    ⟨bit Q (exec t) (lift e (L.payload t 0)),fun _ => Fin.last (m+(l+1))⟩
  keeps _ _ _ _ := keep _ _ _

def loader : Loader m ((table L exec j).size k) k 1 :=
  let p := (table L exec j).compile L.tape (L.payload j 0) k
  ⟨p.tape,fun i _ => p.output (i.val,())⟩

theorem size : (table L exec j).size k ≤ c + k*2 :=
  Arithmetic.Batch.size_le _ (fun _ _ _ => le_rfl)

theorem formula (x : Bits m) (i : Fin k) (v : Fin 1) :
    (loader L exec j).answer x i v = (x (exec i) && !(L.answer x i 0)) := by
  let spec := fun u (y : Unit → Bool) =>
    ∀ hu : u < k, y () = (x (exec ⟨u,hu⟩) && !(L.answer x ⟨u,hu⟩ 0))
  refine (table L exec j).compile_correct L.tape (L.payload j 0) x spec ?_ i i.isLt i.isLt
  intro t ht l e Q kept ht'
  simp only [Ports.bits,table,dif_pos ht,Function.comp_apply]
  rw [value,kept.use]
  rfl

end Arm

def one {n : ℕ} (i : Fin n) : Fin 1 ↪ Fin n := ⟨fun _ => i,fun _ _ _ => Subsingleton.elim _ _⟩

theorem set_bit {n : ℕ} (i : Fin n) (x : Bits n) (y : Bits 1) :
    mask (one i) x y = if y 0 then CliffordT.flip i x else x := by
  funext j
  by_cases e : j = i
  · subst j
    have t := fill_apply (one i) x (fun l => x (one i l) ^^ y l) 0
    change mask (one i) x y i = (x i ^^ y 0) at t
    rw [t]
    cases h : y 0 <;> simp
  · rw [mask,fill_outside _ _ _ _ (fun ⟨_,h⟩ => e h.symm)]
    split <;> simp [e]

open Exterior.Batch

namespace Arm
variable {a : Plan} {m k n q h g : ℕ} {T : Type} [Fintype T]
    (r : Route n a.d g) (run : Fin n)
    (D P : Dictionary (h+1) a.d) (side : Bool)

structure Free (r : Route n a.d g) (run : Fin n) : Prop where
  tag : run ≠ r.enabled
  addr : ∀ i, r.addr i ≠ r.enabled
  source : ∀ i, r.source i ≠ r.enabled

def result (x : Bits n) : Bits 1 := fun _ => x run && !(Lane.failure a r D P side x)
def arm := mutate (one r.enabled) (result (a := a) r run D P side)

theorem stable (free : Free (a := a) r run) (x : Bits n) :
    result (a := a) r run D P side (arm (a := a) r run D P side x) =
      result (a := a) r run D P side x := by
  have addr : CliffordT.flip r.enabled x ∘ r.addr = x ∘ r.addr :=
    funext fun i => flip_other (free.addr i) x
  have src : CliffordT.flip r.enabled x ∘ r.source = x ∘ r.source :=
    funext fun i => flip_other (free.source i) x
  rw [arm,mutate,set_bit]
  split
  · funext i

    simp only [result,Lane.failure,Guard.failed,Route.command,addr,src,flip_other free.tag]
  · rfl

variable (C : Catalog a m 0 h) (E : LaneMap T n m k) (small : k ≤ 2^(h+1)) (j : Fin k)

def loaded :=
  loader ((C.guard E r side small).loader (Catalog.request small)) (E.wire run) j

def wires := m + (table ((C.guard E r side small).loader (Catalog.request small))
    (E.wire run) j).size k + k*1

def word (fit : wires r run side C E small j ≤ q) :=
  applyMask E (one r.enabled) (loaded r run side C E small j) fit

theorem runs (fit : wires r run side C E small j ≤ q) (room : m ≤ q)
    (free : Free (a := a) r run)
    (fixed : ∀ t z, C.Fixed (E.encode (t,z)) (E.encode (t,fun _ _ => false)))
    (eqD : ∀ t, read C E side t = D) (eqP : ∀ t, read C E (!side) t = P) :
    Exterior.Batch.Runs (Particle.common E room) (Particle.common E room)
      (word r run side C E small j fit) (atLabel (arm (a := a) r run D P side)) 0 := by
  apply mask_runs _ _ _ _ _ _ (stable r run D P side free)
  intro t z i
  funext v
  rw [loaded,formula,C.guard_locality E r side small fixed]
  change (E.encode (t,z) (E.slot (i,run)) &&
    !(Lane.failure a r (read C E side t) (read C E (!side) t) side (z i))) = _
  rw [E.read,eqD,eqP]
  rfl

end Arm
end Fourier.Staircase.Cauchy
