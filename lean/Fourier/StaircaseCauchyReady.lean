import Fourier.StaircaseCauchyUpdate

/-!
# Injection of a rank and arming its sampled descriptors

Both sides use the same bits and the same reversible guard. The left
launch erases its private label exactly when the guard succeeds.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Wires

variable {a : Plan} {n h : ℕ} {I : Type} (w : Wires a n)
    (right : Bool) (src : I ↪ Bits (a.d+1)) (D P : Dictionary (h+1) a.d)

def seed (a : Plan) (right : Bool) (s : Bits (a.d+1)) (v : Bits (g a)) (live : Bool) :
    Payload a where
  slot := v
  row := if right then fun _ => false else s
  col := if right then s else fun _ => false
  enabled := live
  left := !right && !live
  reject := false

def start (i : I) := w.pack (seed a right (src i) (fun _ => false) false)

theorem start_inj : Function.Injective (w.start right src) := by
  intro i j e
  have r := w.injective_pack e
  apply src.injective
  cases right
  · exact congrArg Payload.row r
  · exact congrArg Payload.col r

def pair (rank : I ↪ Bits n) (tag : ∀ i, rank i w.run = false) : (I ⊕ I) ↪ Bits n where
  toFun := Sum.elim rank (w.start right src)
  inj' := by
    rintro (i|i) (j|j) e
    · exact congrArg Sum.inl (rank.injective e)
    · have eq := congrFun e w.run
      simp [start,tag] at eq
    · have eq := congrFun e w.run
      simp [start,tag] at eq
    · exact congrArg Sum.inr (w.start_inj right src e)

def hit (a : Plan) (right : Bool) (src : I ↪ Bits (a.d+1)) (D P : Dictionary (h+1) a.d)
    (p : Fin a.J × I) : Bool :=
  !(Guard.failed D P a.R right ⟨p.1.val,src p.2,fun _ => false,false⟩)

def ready : Seeds a I n := fun p =>
  w.pack (seed a right (src p.2) (address a p.1) (hit a right src D P p))

theorem slot (p : Fin a.J × I) (b : Bool) :
    ((w.route right).command (w.pack (seed a right (src p.2) (address a p.1) b))).slot =
      p.1.val := by
  have e : w.pack (seed a right (src p.2) (address a p.1) b) ∘ w.desc = address a p.1 :=
    funext fun j => w.rd_desc _ j
  exact (congrArg Boolean.Compare.value e).trans (value_address _)

theorem label (s : Bits (a.d+1)) (v : Bits (g a)) (b : Bool) :
    ((w.route right).command (w.pack (seed a right s v b))).query = s := by
  funext j
  cases right
  · exact w.rd_row _ j
  · exact w.rd_col _ j

theorem active (p : Fin a.J × I) (b : Bool) :
    (!(Lane.failure a (w.route right) D P right
      (w.pack (seed a right (src p.2) (address a p.1) b)))) = hit a right src D P p := by
  simp only [Lane.failure,Guard.failed,slot,label,hit]

theorem origin : Origin a (w.route right) D P right src (w.ready right src D P) where
  blank p j := by
    cases right
    · exact w.rd_col _ j
    · exact w.rd_row _ j
  slot p := w.slot _ _ _ _
  label p := w.label _ _ _ _
  active p := by rw [ready,active]; exact w.rd_en _

def clean (x : Bits n) := if right then x else controlledFlip w.enable w.marker x

theorem prepared (p : Fin a.J × I) :
    w.clean right (Arm.arm (a := a) (w.route right) w.run D P right
      (fill w.desc (w.start right src p.2) (address a p.1))) =
    w.ready right src D P p := by
  have e : fill w.desc (w.start right src p.2) (address a p.1) =
      w.pack (seed a right (src p.2) (address a p.1) false) := w.put_slot _ _
  rw [e,Arm.arm,mutate,set_bit,Arm.result,rd_run,Bool.true_and,active]
  change w.clean right (if hit a right src D P p then
    CliffordT.flip w.enable _ else _) = _
  rw [toggle_enable,ready]
  cases r : hit a right src D P p <;> cases right <;>
    simp [clean,controlledFlip,toggle_marker,seed]

end Wires
end Fourier.Staircase.Cauchy
