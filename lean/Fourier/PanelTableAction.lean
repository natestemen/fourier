import Fourier.PanelRecords

/-!
# Stable exchange using the hit table alone

The two active lengths and starting rank are sums of run lengths
minus their pending column sums. The phase uses the two row totals of
each pending color. All expressions on the right side of the transport
formula are functions of the compressed labels.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut.Panel
open Finset Equiv

variable {N n k : ℕ} {R S ι : Type}

/-- The initial region and both exchanged panels consist of whole runs.
Empty runs may be assigned to any of the three regions. -/
structure Bands (L : Fin N → R) (P : Plan N) where
  start : Finset R
  first : Finset R
  second : Finset R
  startPos : ∀ t, L t ∈ start ↔ t ∈ P.initial
  firstPos : ∀ t, L t ∈ first ↔ t ∈ P.X
  secondPos : ∀ t, L t ∈ second ↔ t ∈ P.Y

namespace Colors

variable (F : Colors n k ι) {L : Fin (n+k) → R} {P : Plan (n+k)}
  (G : Bands L P) (T : F.Record L)

def rowTotal (J : Finset R) (i : ι) := ∑ r ∈ J, T.val r i

variable [Fintype ι]

def actual (J : Finset R) :=
  ∑ r ∈ J, ((run L r).card - ∑ i, T.val r i)

def parity := ∑ i, F.rowTotal T G.first i * F.rowTotal T G.second i

theorem total_mass {m : ℕ} (f : Fin m → Fin (n+k)) {J : Finset R}
    {U : Finset (Fin (n+k))} (e : ∀ t, L t ∈ J ↔ t ∈ U) :
    (∑ r ∈ J, mass f (run L r)) = mass f U := by
  rw [total_over,mass_filter]
  congr 1
  ext j
  simp only [mem_filter,e]

theorem actual_mass (a : Mask n k) {J : Finset R}
    {U : Finset (Fin (n+k))} (e : ∀ t, L t ∈ J ↔ t ∈ U) :
    F.actual (F.record L a) J = mass (slot a) U := by
  rw [← total_mass (slot a) e,actual]
  exact sum_congr rfl fun _ _ => (F.active_length _ _).symm

theorem parity_eq (a : Mask n k) :
    F.parity G (F.record L a) = F.exponent P a := by
  rw [parity,exponent_eq]
  refine sum_congr rfl fun i _ => ?_
  exact congrArg₂ (· * ·) (total_mass (F.occurrence a i) G.firstPos)
    (total_mass (F.occurrence a i) G.secondPos)

theorem active_data (a : Mask n k) :
    let Q := P.onList (slot a)
    F.actual (F.record L a) G.start = Q.a ∧
    F.actual (F.record L a) G.first = Q.x ∧
    F.actual (F.record L a) G.second = Q.y :=
  ⟨(F.actual_mass a G.startPos).trans (P.restricted_start _).symm,
    (F.actual_mass a G.firstPos).trans (P.restricted_x _).symm,
    (F.actual_mass a G.secondPos).trans (P.restricted_y _).symm⟩

def activePlan : Plan n where
  a := F.actual T G.start
  b := F.actual T G.start + F.actual T G.first
  c := F.actual T G.start + F.actual T G.first + F.actual T G.second
  ab := Nat.le_add_right _ _
  bc := Nat.le_add_right _ _
  fit := by
    obtain ⟨a,rfl⟩ : ∃ a, T = F.record L a := ⟨_,(F.choose_record L T).symm⟩
    obtain ⟨s,x,y⟩ := F.active_data G a
    rw [s,x,y]
    generalize P.onList (slot a) = Q
    have := Q.ab
    have := Q.bc
    have := Q.fit
    unfold Plan.x Plan.y
    omega

theorem active_plan (a : Mask n k) :
    F.activePlan G (F.record L a) = P.onList (slot a) := by
  obtain ⟨s,x,y⟩ := F.active_data G a
  have ext {A B : Plan n} (h : A.a = B.a) (j : A.b = B.b) (l : A.c = B.c) : A = B := by
    cases A; cases B; simp_all
  apply ext
  · exact s
  · simp only [activePlan,s,x,Plan.x,Nat.add_sub_of_le (P.onList (slot a)).ab]
  · simp only [activePlan,s,x,y,Plan.x,Plan.y,Nat.add_sub_of_le (P.onList (slot a)).ab,
      Nat.add_sub_of_le (P.onList (slot a)).bc]

variable {D : Fin (n+k) → S} [Fintype S] [LinearOrder S]

/-- Equations (18)–(19) at a hit-table coordinate. -/
theorem table_action {z : Label (n+k) → ℂ} (hz : Horizontal L z) (alt : F.Alternating z)
    (out : Monotone D) (u : Reorder L D P.perm) :
    F.read D (left P.perm z) (F.reindex u T) =
      ((-1 : ℂ) ^ F.parity G T) • left (F.activePlan G T).perm (F.read L z T) := by
  have hp := F.parity_eq G (F.chooseMask L T)
  have hq := F.active_plan G (F.chooseMask L T)
  rw [choose_record] at hp hq
  rw [hp,hq]
  exact F.read_route hz alt out P u T

end Colors
end Fourier.Young.Cut.Panel
