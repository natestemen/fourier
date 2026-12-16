import Fourier.OpenColumn
import Fourier.ColumnAssignment

/-!
# The boundary of a column with a live incoming tableau

Root a signed row chain at an arbitrary tableau and sum over the
physical placement choices. The incoming tableau in this expression
is recovered from the active prefix of the left index. All other
tableau data factor out, even for coherent initial assignments.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow.ColumnInput
open Contents Young Young.StripSeed Strip InputStrip

variable {m n M h k : ℕ} {K : Shape m} {R : Shape M} {s : Orientation}

def test (u : ColumnInput K n) (P : Tableau K) : Law n :=
  fun F => ∑ i, F (u.perm i) * u.amp i P

theorem test_push (u : ColumnInput K n) (len : M = m+k)
    (v : Valid (dualSign s) K.val R.val) (fit : M ≤ n+h)
    (W : Tableau R) (F : GroupN (n+h) → ℂ) :
    (u.push len v h fit).test W F =
      ∑ V : Tableau K, (vector v len V W : ℂ) *
        Law.push u.start len h (dualSign s) (u.test V) F := by
  change (∑ i : u.Index × Placement k h, F (Placement.run u.start len (u.perm i.1) i.2) *
    ∑ V, ((i.2.weight (dualSign s) * vector v len V W : ℝ) : ℂ) * u.amp i.1 V) = _
  rw [Fintype.sum_prod_type,Finset.sum_comm]
  simp only [Law.push,test,Finset.mul_sum,Complex.ofReal_mul]
  conv_rhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun V _ => Finset.sum_congr rfl fun i _ => ?_
  ring

end Fourier.DiagramWindow.ColumnInput

namespace Fourier.RectangleSchedule.Geometry
open Contents Strip Young Young.StripSeed Young.SignedInduction DiagramWindow Edge
variable {g : Geometry} {r q j i n : ℕ}

abbrev Root := ∀ m : ℕ, SignedInduction.Path m → ℂ
abbrev Address := Σ m : ℕ, SignedInduction.Path m

def address {B : Shape n} (Y : Tableau B) (k : ℕ) : Address :=
  ⟨min k n,take Y (min_le_right _ _)⟩

theorem address_eq {B : Shape n} (Y : Tableau B) (hk : i ≤ n) :
    address Y i = ⟨i,take Y hk⟩ := by
  have aux (a b : ℕ) (ha : a ≤ n) (hb : b ≤ n) (e : a = b) :
      (⟨a,take Y ha⟩ : Address) = ⟨b,take Y hb⟩ := by subst b; rfl
  exact aux _ _ _ _ (min_eq_left hk)

def origin (f : Root) {B : Shape n} (Y : Tableau B) (k : ℕ) :=
  f (address Y k).1 (address Y k).2

theorem origin_eq (f : Root) {B : Shape n} (Y : Tableau B) (hk : i ≤ n) :
    origin f Y i = f i (take Y hk) := by rw [origin,address_eq Y hk]

namespace ColumnStart

variable (x : g.ColumnStart r q j) (signs : g.Opposite r q) (hj : j < q) (u : x.Corner)

def lookupLaw {m n : ℕ} {A : Shape m} (v : ColumnInput A n) (T : Address) : Law n :=
  if e : T.fst = m then
    let b := (e ▸ T.snd : SignedInduction.Path m)
    if a : b.fst = A then v.test (a ▸ b.snd) else fun _ => 0
  else fun _ => 0

abbrev baseLaw (x : g.ColumnStart r q j) (u : x.Corner) := lookupLaw u

def placements (p : Law x.live.card) : (i : ℕ) → i ≤ r → Law (x.count i)
  | 0, _ => p
  | i+1, hi => Law.push (x.fit hj (Nat.le_of_lt hi)) (x.oldLen hi) (x.active i)
      (g.sign (row i)) (placements p i (Nat.le_of_lt hi))

theorem old_le (hi : i ≤ r) : (x.old 0).card ≤ (x.old i).card := by
  induction i with
  | zero => rfl
  | succ i ih =>
    rw [x.oldLen hi]
    exact (ih (by omega)).trans (Nat.le_add_right _ _)

def transfer (a : Young.Cut.Mask (x.old r).card (g.capacity (col j))) : Root :=
  fun d T => Law.mask (x.length_eq signs hj) (g.sign (col j))
    (x.placements hj (x.baseLaw u ⟨d,T⟩) r le_rfl) a

theorem prefix_address {m k : ℕ} {A : Shape m} {B : Shape n} {s : Orientation}
    {V : Tableau A} {W : Tableau B} (v : Valid s A.val B.val) (e : n = m+k)
    (nz : vector v e V W ≠ 0) (hi : i ≤ m) : address V i = address W i := by
  have le : m ≤ n := by omega
  rw [address_eq V hi,address_eq W (hi.trans le)]
  have he := RowPath.take_take W hi le
  rw [take_eq W le V (vector_prefix v e V W nz)] at he
  exact congrArg (Sigma.mk i) he

theorem test_history (hi : i ≤ r) (W : Tableau (x.oldShape i)) (F : GroupN (x.count i) → ℂ) :
    ((x.path signs hj i hi).input u).test W F =
      g.rowWave x.old i W *
        x.placements hj (x.baseLaw u (address W (x.old 0).card)) i hi F := by
  induction i with
  | zero =>
    rw [address_eq W le_rfl,take_full,rowWave,if_pos (show (x.oldShape 0).val = x.old 0 from rfl),one_mul]
    simp only [baseLaw,lookupLaw,↓reduceDIte]
    rfl
  | succ i ih =>
    have old : Valid (dualSign (g.sign (col j))) (x.old i) (x.old (i+1)) := by
      rw [← signs i hi j hj]
      exact (x.oldLink hi).1
    have ext : g.rowWave x.old (i+1) W =
        ColumnInput.extend (K := x.oldShape i) (R := x.oldShape (i+1)) (x.oldLen hi) old
          (g.rowWave x.old i) W := by
      revert old
      rw [← signs i hi j hj]
      exact fun h => rowWave_extend (A := x.oldShape i) g x.old i W (x.oldLen hi) h rfl rfl
    change (((x.path signs hj i (by omega)).input u).push (s := g.sign (col j)) (x.oldLen hi)
      (R := x.oldShape (i+1)) old (x.active i) (x.fit hj hi)).test W F = _
    rw [ColumnInput.test_push,ext,ColumnInput.extend,Finset.sum_mul,placements,signs i hi j hj]
    refine Finset.sum_congr rfl fun V _ => ?_
    by_cases nz : vector (κ := x.oldShape i) (ν := x.oldShape (i+1))
        old (x.oldLen hi) V W = 0
    · simp [nz]
    have e := prefix_address (A := x.oldShape i) (B := x.oldShape (i+1))
      old (x.oldLen hi) nz (x.old_le (by omega))
    simp only [Law.push,ih (Nat.le_of_lt hi),e,Finset.mul_sum]
    refine Finset.sum_congr rfl fun p _ => ?_
    ring

theorem openInput_factor (Q : Tableau (x.oldShape r)) (a : Young.Cut.Mask (x.old r).card
    (g.capacity (col j))) (l : Label (x.old r).card) :
    openInput signs hj Q u a l =
      origin (x.transfer signs hj u a) l.2.1 (x.old 0).card *
        Young.Cut.atRight Q (g.rowWave x.old r) l := by
  obtain ⟨A,Y,Z⟩ := l
  by_cases he : A = x.oldShape r
  · subst A
    by_cases h : Z = Q
    · subst Z
      simp only [openInput,ColumnInput.prepare,Finset.sum_apply,Young.Cut.signedInput,
        Young.Cut.atRight,↓reduceDIte,↓reduceIte]
      rw [mul_comm]
      exact x.test_history signs hj u le_rfl Y
        (fun p => (Young.Cut.assignment (g.sign (col j))
          (Young.Cut.readMask (x.length_eq signs hj) p) a : ℂ))
    · simp [openInput,ColumnInput.prepare,Finset.sum_apply,Young.Cut.signedInput,
        Young.Cut.atRight,h]
  · simp [openInput,ColumnInput.prepare,Finset.sum_apply,Young.Cut.signedInput,
      Young.Cut.atRight,he]

end ColumnStart
end Fourier.RectangleSchedule.Geometry
