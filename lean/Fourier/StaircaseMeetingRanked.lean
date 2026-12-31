import Fourier.StaircaseMeetingTable

/-!
# Boolean cost of the signed content conversion

A generic equal-key rank primitive suffices. It is the within-run
counter after a stable sort followed by the inverse permutation. No
primitive operates on shapes, tableaux or signed words.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Diagonal
open CliffordT RectangleSchedule.UnitGrid.Chunks Strip
open Exchange.OpenRun.Padding.Active

local notation "bundle" => Exchange.OpenRun.Padding.Active.pack

/-- Stable rank among equal integer keys for arbitrary arrays. -/
def Ranked (n w u : ℕ) : Prop :=
  ∃ j : Boolean.Job (n*w) (n*w), j.size ≤ u ∧
    ∀ x : Fin n → ℕ, Fits w x →
      Port.Join.answer j (bundle w x) = bundle w (rank x)

variable {b d u n v k : ℕ} (s : Orientation) (pos : 0 < b) (large : 2*b < 2^d)
    (lib : Library (2*b) (d+1) u)

include large lib in
private theorem pointwise {x : Table b → Bits n} (nz : 0 < n)
    {a c y : Table b → Fin (2*b) → ℕ}
    (A : CanWrite u v x (fun z => bundle (d+1) (a z)))
    (B : CanWrite u k x (fun z => bundle (d+1) (c z)))
    (fa : ∀ z, Fits (d+1) (a z)) (fc : ∀ z, Fits (d+1) (c z))
    (F : Formula) (small : F.weight ≤ 128)
    (eq : ∀ z i, F.value (a z i) (c z i) (b+2^d) 0 0 = y z i) :
    CanWrite u (v+(k+(1+(1+1)))+1) x (fun z => bundle (d+1) (y z)) := by
  let off : Fin (2*b) → ℕ := fun _ => b+2^d
  let zero : Fin (2*b) → ℕ := fun _ => 0
  have offset : CanWrite u 1 x (fun _ => bundle (d+1) off) :=
    CanWrite.wires lib nz (fun _ => .inr ⟨_,fun _ => rfl⟩)
  have blank : CanWrite u 1 x (fun _ => bundle (d+1) zero) :=
    CanWrite.wires lib nz (fun _ => .inr ⟨_,fun _ => rfl⟩)
  obtain ⟨j,bound,ok⟩ := lib.arithmetic le_rfl F small
  have fo : Fits (d+1) off := by intro i; dsimp [off];rw [pow_succ];omega
  have fz : Fits (d+1) zero := fun _ => Nat.two_pow_pos _
  refine (A.append (B.append (offset.append (blank.append blank)))).follow
    ⟨j,by simpa using bound,fun z => ?_⟩
  exact (ok _ _ _ _ _ (fa z) (fc z) fo fz fz).trans (congrArg (bundle (d+1)) (funext (eq z)))

include pos large lib

theorem write : CanWrite u 4 (boxes (b := b) s d) (tape s d) := by
  have nz : 0 < 2*b*(d+1) + 2*b*(d+1) := by positivity
  have a : CanWrite u 0 (boxes (b := b) s d) (fun z => bundle (d+1) (points s true z)) :=
    CanWrite.read (fun i => ⟨i.castAdd _,fun _ => Fin.append_left _ _ _⟩)
  have c : CanWrite u 0 (boxes (b := b) s d) (fun z => bundle (d+1) (points s false z)) :=
    CanWrite.read (fun i => ⟨Fin.natAdd _ i,fun _ => Fin.append_right _ _ _⟩)
  exact (pointwise large lib nz a c (fit_points s large true) (fit_points s large false)
    encode (by decide) (encode_at s)).eq (fun z => (tape_eq s z).symm)

theorem read (ranks : Ranked (2*b) (d+1) u) :
    CanWrite u 10 (tape (b := b) s d) (boxes s d) := by
  have nz : 0 < 2*b*(d+1) := by positivity
  have a : CanWrite u 0 (tape (b := b) s d) (fun z => bundle (d+1) (labels s d z)) :=
    CanWrite.refl.eq (tape_eq s)
  obtain ⟨j,bound,ok⟩ := ranks
  have c : CanWrite u 1 (tape (b := b) s d) (fun z => bundle (d+1) (rank (labels s d z))) :=
    a.follow (w := 1) ⟨j,by simpa using bound,fun z => ok _ (fit_labels s large z)⟩
  have fc (z : Table b) : Fits (d+1) (rank (labels s d z)) := by
    intro i
    rw [pow_succ,rank]
    have h := Finset.card_filter_le (Finset.univ : Finset (Fin (2*b)))
      (fun j => j < i ∧ labels s d z j = labels s d z i)
    rw [Finset.card_univ,Fintype.card_fin] at h
    omega
  have side (p : Bool) : CanWrite u 5 (tape (b := b) s d)
      (fun z => bundle (d+1) (points s p z)) :=
    pointwise large lib nz a c (fit_labels s large) fc (decode p)
      (by cases p <;> decide) (decode_at s p)
  exact (side true).append (side false)

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Diagonal
