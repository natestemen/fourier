import Fourier.StaircaseMeetingPack
import Fourier.StaircaseActiveFromRuns
import Fourier.StaircaseActiveSites

/-!
# Recovering the three axes and the unchanged header

The processor already contains its two oriented run lists and the
orientation bit. The header used by the exchange decoder is therefore
recoverable from the processor alone. No extra label is left on the cut.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT Exchange.OpenRun Exchange.OpenRun.Padding.Active
open Cauchy.Cuts

variable {α β : Type} {m k n u c l j : ℕ} {a : FiniteExterior.Plan}
    {x : α → Bits n} {y : α → Bits k} {z : α → Bits l}

theorem CanWrite.pre (A : CanWrite u c x y) (σ : β → α) : CanWrite u c (x ∘ σ) (y ∘ σ) := by
  obtain ⟨p,q,h⟩ := A
  exact ⟨p,q,fun z => h (σ z)⟩

theorem CanWrite.cons {b : α → Bool} (A : CanWrite u c x (fun z (_ : Fin 1) => b z))
    (B : CanWrite u j x y) :
    CanWrite u (c+j) x (fun z => Fin.cons (α := fun _ => Bool) (b z) (y z)) := by
  let f := Fin.cons (α := fun _ => Fin (1+k)) ((0 : Fin 1).castAdd k) (Fin.natAdd 1)
  apply ((A.append B).select f).eq
  intro z
  funext i
  cases i using Fin.cases <;>
    simp only [f,Function.comp_apply,Fin.cons_zero,Fin.cons_succ,Fin.append_left,Fin.append_right]

theorem CanWrite.wire {b : α → Bool} (r : ∃ i, ∀ z, x z i = b z) :
    CanWrite u 0 x (fun z (_ : Fin 1) => b z) := CanWrite.read (fun _ => r)

theorem wires_of (r : Reads x y) : Wires x y := by
  intro i
  obtain ⟨j,h⟩ := r i
  exact .inl ⟨j,fun z => (h z).symm⟩

theorem self_read (x : α → Bits n) : Reads x x := fun j => ⟨j,fun _ => rfl⟩

namespace Rebuild
variable (B : Setup m a u) {R : α → YoungDiagram}

def cache (R : α → YoungDiagram) (z : α) := Runs.code a (R z) (B.data (R z))

include B in
theorem pos : 0 < Runs.one a := Nat.add_pos_left B.depth _

theorem from_cache (cap : ∀ z, (R z).card ≤ m) :
    CanWrite u 33 (cache B R) (fun z => shape m (R z)) := by
  let X := B.input (cache B R) (pos B)
  have H : Room X m := B.room _ _
  have short : a.K-1 ≤ X.cap := (Nat.le_succ _).trans B.more
  let A := Axes.of_runs H R (B.data ∘ R) cap (fun z => B.normal _ (cap z))
    (self_read (cache B R)) rfl short
  exact CanWrite.ofTask (A.write H) (show 33 ≤ 33 from le_rfl)

theorem to_cache (cap : ∀ z, (R z).card ≤ m) (r : Reads x (fun z => shape m (R z)))
    (nz : 0 < n) :
    CanWrite u 790 x (cache B R) := by
  let X := B.input x nz
  have H : Room X m := B.room _ _
  have short : a.K-1 ≤ X.cap := (Nat.le_succ _).trans B.more
  let A : Axes X m R := ⟨cap,H.axes R cap r false,H.axes R cap r true⟩
  let norm := fun z => B.normal _ (cap z)
  have canon : ∀ z, Runs.Describes a (R z) (B.data (R z)) := fun z => (norm z).describes rfl
  refine CanWrite.ofTask (A.profile H rfl short norm canon) ?_
  rw [profile_price,show A.rows.price = 1 from rfl,show A.cols.price = 1 from rfl]

theorem oriented {s : α → Strip.Orientation} (cap : ∀ z, (DiagramWindow.orient (s z) (R z)).card ≤ m)
    (nz : 0 < n) (bit : ∃ i, ∀ z, x z i = Port.vertical (s z))
    (r : Reads x (cache B (fun z => DiagramWindow.orient (s z) (R z)))) :
    CanWrite u 73 x (fun z => shape m (R z)) := by
  let X := B.input x nz
  have H : Room X m := B.room _ _
  have short : a.K-1 ≤ X.cap := (Nat.le_succ _).trans B.more
  let A := Axes.of_runs H _ _ cap (fun z => B.normal _ (cap z)) r rfl short
  let D := Axes.recover (D := R) H s bit A
  exact CanWrite.ofTask (D.write H) (show 73 ≤ 73 from le_rfl)

variable (F : Layer α m a)

theorem ready_pos : 0 < Port.Lists.wires a (2*m) B.depth :=
  Nat.add_pos_right _ (Nat.add_pos_left (Nat.succ_pos 0) _)

theorem ready_header : CanWrite u 146 (F.ready B) F.header := by
  have r : Reads (F.ready B) (F.banks B) := fun i =>
    ⟨Fin.natAdd _ i,fun z => Fin.append_right _ _ _⟩
  have e : ∃ i, ∀ z, F.ready B z i = Port.vertical (F.sign z) :=
    r (Runs.marker a) |>.imp (by
      intro j h z
      rw [h,Layer.banks,Runs.marker,Runs.input,Fin.append_left])
  have s : Reads (F.ready B) (fun z => Fin.append (cache B F.R z) (cache B F.S z)) :=
    Reads.right (y := fun z (_ : Fin 1) => Port.vertical (F.sign z)) r
  exact (CanWrite.wire e).cons ((oriented B (R := F.prior) F.rBound (ready_pos B) e s.left).append
    (oriented B (R := F.later) F.sBound (ready_pos B) e s.right))

structure Acts : Prop where
  write : CanWrite u 12088 F.outer (F.ready B)
  read : CanWrite u 6667 (F.inner B) F.body

theorem valley (v : F.Valley) : Acts B F where
  write := CanWrite.ofTask (F.sendIn B v) (F.pricesIn B v).1.le
  read := CanWrite.ofTask (F.restoreIn B v) (F.pricesIn B v).2.le

theorem peak (v : F.Peak) : Acts B F where
  write := CanWrite.ofTask (F.sendOut B v) ((F.pricesOut B v).1.le.trans (by decide))
  read := CanWrite.ofTask (F.restoreOut B v) ((F.pricesOut B v).2.le.trans (by decide))

theorem recover (P : Acts B F) : CanWrite u 6959 (F.ready B) F.outer :=
  let h := ready_header B F
  h.append ((h.append CanWrite.refl).follow P.read)

end Rebuild
end Fourier.Staircase.Sweep.Mobile.MeetingEdge
