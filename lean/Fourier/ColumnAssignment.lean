import Fourier.EmptyColumn
import Fourier.ColumnComposition
import Fourier.MaskSplice

/-!
# Physical assignments in a column

Each new hit inserts one slot at a chosen position of its row. These
choices have the placement weights, followed by the signed assignment
of pending names. Neither operation depends on tableau entries. The
signed tableau wave on the old row strips factors out of the exact
column preparation, including on labels of the wrong shape.
-/

noncomputable section
open scoped Classical

namespace Fourier.DiagramWindow
open Contents Strip Young Young.StripSeed Young.SignedInduction
open InputStrip (Placement)

variable {m n M k h : ℕ} {K : Shape m} {R : Shape M}

abbrev Law (n : ℕ) := (GroupN n → ℂ) → ℂ

def Law.push (start : m ≤ n) (len : M = m+k) (h : ℕ) (d : Orientation)
    (p : Law n) : Law (n+h) :=
  fun F => ∑ u : Placement k h,
    (u.weight d : ℂ) * p (fun g => F (Placement.run start len g u))

def Law.mask (e : n = m+k) (s : Orientation) (p : Law n) (b : Cut.Mask m k) : ℂ :=
  p (fun g => (Cut.assignment s (Cut.readMask e g) b : ℂ))

theorem Law.push_congr {m' n' M' k' h' : ℕ} {p : Law n} {p' : Law n'}
    {start : m ≤ n} {start' : m' ≤ n'} {len : M = m+k} {len' : M' = m'+k'}
    {s : Orientation} (em : m = m') (en : n = n') (eM : M = M') (eh : h = h')
    (eq : HEq p p') :
    HEq (Law.push start len h s p) (Law.push start' len' h' s p') := by
  subst m' n' M' h'
  obtain rfl : k = k' := by omega
  cases eq
  rfl

theorem Law.mask_congr {m' n' : ℕ} {p : Law n} {p' : Law n'}
    {e : n = m+k} {e' : n' = m'+k} {s : Orientation} (em : m = m') (eq : HEq p p') :
    HEq (Law.mask e s p) (Law.mask e' s p') := by
  subst m' n' n
  cases eq
  rfl

namespace ColumnInput

/-- Test against arbitrary complex weights on the completed image permutation. -/
def Factors (u : ColumnInput K n) (p : Law n) (v : Tableau K → ℂ) : Prop :=
  ∀ (F : GroupN n → ℂ) (T : Tableau K), (∑ i, F (u.perm i) * u.amp i T) = p F * v T

theorem initial_factors (start : m ≤ n) (V : Tableau K) :
    (initial start V 1 (fun _ _ h _ => h)).Factors (fun F => F 1)
      (fun T => if T = V then 1 else 0) := by
  intro F T
  simp [initial]

def extend (len : M = m+k) {d : Orientation} (v : Valid d K.val R.val)
    (w : Tableau K → ℂ) (W : Tableau R) : ℂ :=
  ∑ V, (vector v len V W : ℂ) * w V

theorem Factors.push {u : ColumnInput K n} {p : Law n} {w : Tableau K → ℂ}
    (e : u.Factors p w) (len : M = m+k) {s : Orientation}
    (v : Valid (dualSign s) K.val R.val) (fit : M ≤ n+h) :
    (u.push len v h fit).Factors (Law.push u.start len h (dualSign s) p)
      (extend len v w) := by
  intro F W
  change (∑ i : u.Index × Placement k h, F (Placement.run u.start len (u.perm i.1) i.2) *
    ∑ V, ((i.2.weight (dualSign s) * vector v len V W : ℝ) : ℂ) * u.amp i.1 V) = _
  rw [Fintype.sum_prod_type,Finset.sum_comm,Law.push,Finset.sum_mul]
  refine Finset.sum_congr rfl fun t _ => ?_
  simp only [extend,Finset.mul_sum,Complex.ofReal_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun V _ => ?_
  have he := e (fun g => F (Placement.run u.start len g t)) V
  calc
    _ = ((t.weight (dualSign s) : ℂ) * (vector v len V W : ℂ)) *
        (∑ i, F (Placement.run u.start len (u.perm i) t) * u.amp i V) := by
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl fun i _ => by ring
    _ = _ := by rw [he]; ring

theorem Factors.prepare {u : ColumnInput K n} {p : Law n} {w : Tableau K → ℂ}
    (a : u.Factors p w) (e : n = m+k) (s : Orientation) (Q : Tableau K)
    (b : Cut.Mask m k) (l : Label m) :
    u.prepare e s Q b l = Law.mask e s p b * Cut.atRight Q w l := by
  simp only [ColumnInput.prepare,Finset.sum_apply,Cut.signedInput,Cut.atRight,Law.mask]
  by_cases h : l.1 = K
  · simp only [dif_pos h]
    split
    · exact a (fun g => ↑(Cut.assignment s (Cut.readMask e g) b)) _
    · simp
  · simp [h]

end ColumnInput
end Fourier.DiagramWindow


namespace Fourier.RectangleSchedule.Geometry
open DiagramWindow Edge Strip Contents Young Young.StripSeed Young.SignedInduction

variable {m n h k i r q j : ℕ} {A : Shape m} {B : Shape n} {g : Geometry}

def rowAtom (s : Orientation) (T : Tableau A) (Y : Tableau B) : ℂ :=
  if le : m ≤ n then
    if v : Valid s A.val B.val then (vector v (Nat.add_sub_of_le le).symm T Y : ℂ)
    else 0
  else 0

theorem rowAtom_eq {s : Orientation} (T : Tableau A) (Y : Tableau B)
    (v : Valid s A.val B.val) (e : n = m+k) :
    rowAtom s T Y = (vector v e T Y : ℂ) := by
  rw [rowAtom,dif_pos (by omega),dif_pos v]
  obtain h : n-m = k := by omega
  subst k
  rfl

theorem rowAtom_suffix {D : Shape (m+k)} (s : Orientation) (T : Tableau A) (Y : Tableau D) :
    rowAtom s T Y = (OpenCell.suffix s T Y : ℂ) := by
  by_cases v : Valid s A.val D.val
  · rw [rowAtom_eq T Y v (k := k) rfl, OpenCell.suffix_valid v]
  · simp [rowAtom,OpenCell.suffix,v]

/-- Canonical signed expansion of a sequence of row strips. The wave
tests each diagram, including the initial one, and can be used with an
arbitrary terminal tableau of any cardinality. -/
def rowWave (g : Geometry) (F : ℕ → YoungDiagram) :
    ℕ → {n : ℕ} → {B : Shape n} → Tableau B → ℂ
  | 0, _, B, _ => if B.val = F 0 then 1 else 0
  | i+1, n, B, Y =>
    if B.val = F (i+1) then
      if le : (F i).card ≤ n then
        let T := take Y le
        rowWave g F i T.2 * rowAtom (g.sign (row i)) T.2 Y
      else 0
    else 0

theorem rowWave_other (g : Geometry) (F : ℕ → YoungDiagram) (i : ℕ)
    (Y : Tableau B) (h : B.val ≠ F i) : g.rowWave F i Y = 0 := by
  cases i <;> rw [rowWave,if_neg h]

private theorem rowWave_step (g : Geometry) (F : ℕ → YoungDiagram) (i : ℕ)
    (Y : Tableau B) (e : (F i).card = m) (le : m ≤ n) :
    g.rowWave F (i+1) Y =
      if B.val = F (i+1) then
        g.rowWave F i (take Y le).2 * rowAtom (g.sign (row i)) (take Y le).2 Y
      else 0 := by
  subst m
  rw [rowWave,dif_pos le]

theorem rowWave_extend (g : Geometry) (F : ℕ → YoungDiagram) (i : ℕ)
    (Y : Tableau B) (e : n = m+k) (v : Valid (g.sign (row i)) A.val B.val)
    (old : A.val = F i) (new : B.val = F (i+1)) :
    g.rowWave F (i+1) Y =
      ColumnInput.extend (K := A) (R := B) e v (g.rowWave F i) Y := by
  have le : m ≤ n := by omega
  rw [rowWave_step g F i Y (old ▸ A.property) le,if_pos new,ColumnInput.extend]
  have off (V : Tableau A) (h : take Y le ≠ ⟨A,V⟩) : vector v e V Y = 0 := by
    by_contra nz
    exact h (take_eq Y le V (vector_prefix v e V Y nz))
  generalize take Y le = U at *
  obtain ⟨K,T⟩ := U
  by_cases ok : K = A
  · subst K
    rw [Fintype.sum_eq_single T]
    · rw [rowAtom_eq T Y v e,mul_comm]
    · intro V ne
      rw [off V (fun h => ne (by simpa using h.symm)),Complex.ofReal_zero,zero_mul]
  · rw [rowWave_other _ _ _ _ (fun h => ok (Subtype.ext (h.trans old.symm))),zero_mul]
    symm
    apply Finset.sum_eq_zero
    intro V _
    rw [off V (fun h => ok (congrArg Sigma.fst h)),Complex.ofReal_zero,zero_mul]


namespace ColumnStart

variable {x : g.ColumnStart r q j} {y : g.ColumnEnd r q j}
  (signs : g.Opposite r q) (hj : j < q) (eq : Unchanged r (column r j) x y)

private theorem reads_next {B : Shape (x.count (i+1))} (Y : Tableau B) :
    x.Reads y Y ↔ B.val = y.emitted (i+1) ∧
      x.Reads y (take Y (x.count_mono (Nat.le_succ i))).2 := by
  constructor
  · intro e
    exact ⟨e.tip,e.prev⟩
  · rintro ⟨last,pre⟩ t ht
    rcases ht.eq_or_lt with he | lt
    · subst t
      rw [take_full]
      exact last
    · have h := pre t (show t ≤ i by omega)
      rw [RowPath.take_take] at h
      exact h

include eq in
theorem rowWave_prefix (hi : i ≤ r) {B : Shape (x.count i)} (Y : Tableau B) :
    g.rowWave y.emitted i Y =
      if x.Reads y Y then (x.path signs hj i hi).emitted Y else 0 := by
  induction i with
  | zero =>
    have e : x.Reads y Y ↔ B.val = y.emitted 0 := by
      refine ⟨fun h => h.tip, fun h t ht => ?_⟩
      obtain rfl : t = 0 := by omega
      rw [take_full]
      exact h
    rw [rowWave,if_congr e.symm rfl rfl]
    rfl
  | succ i ih =>
    let le := x.count_mono (Nat.le_succ i)
    let T := take Y le
    have step : (x.path signs hj (i+1) hi).emitted Y =
        (x.path signs hj i (Nat.le_of_lt hi)).emitted T.2 *
        (OpenCell.suffix (dualSign (g.sign (col j))) T.2 Y : ℂ) := rfl
    rw [rowWave_step g y.emitted i Y (eq.emitted_size (Nat.le_of_lt hi)) le,
      ih (Nat.le_of_lt hi),signs _ hi _ hj,step]
    have e := rowAtom_suffix (k := x.active i) (m := x.count i) (D := B)
      (dualSign (g.sign (col j))) T.2 Y
    erw [e]
    simp only [reads_next,ite_and,ite_mul,zero_mul]
    rfl

include eq in
theorem rowWave_eq {B : Shape (x.count r)} (Y : Tableau B) :
    g.rowWave y.emitted r Y =
      if x.Reads y Y then (x.path signs hj r le_rfl).emitted Y else 0 :=
  rowWave_prefix signs hj eq le_rfl Y

variable (x)

theorem fit (hj : j < q) (hi : i ≤ r) : (x.old i).card ≤ x.count i := by
  induction i with
  | zero => exact x.start hj
  | succ i ih =>
    rw [count,x.active_eq hi,x.oldLen hi]
    have := ih (by omega)
    omega

def history (hj : j < q) : (i : ℕ) → i ≤ r → Law (x.count i)
  | 0, _ => fun F => F 1
  | i+1, hi => Law.push (x.fit hj (Nat.le_of_lt hi)) (x.oldLen hi) (x.active i)
      (g.sign (row i)) (history hj i (Nat.le_of_lt hi))

def assignment (signs : g.Opposite r q) (hj : j < q) :
    Young.Cut.Mask (x.old r).card (g.capacity (col j)) → ℂ :=
  Law.mask (x.length_eq signs hj) (g.sign (col j)) (x.history hj r le_rfl)

theorem history_factors (empty : g.right = ⊥) (hi : i ≤ r) :
    ((x.path signs hj i hi).input (x.startVec hj)).Factors
      (x.history hj i hi) (g.rowWave x.old i) := by
  induction i with
  | zero =>
    have base : (g.rowWave x.old 0 (B := x.oldShape 0)) =
        (fun T => if T = x.seed then (1:ℂ) else 0) := by
      funext T
      have ht : T = x.seed := Tableau.ext fun u => by
        have bound : u.val < (x.old 0).card := u.isLt
        have hz : (x.old 0).card = 0 := by rw [x.old_empty empty]; rfl
        omega
      rw [rowWave,if_pos ht,if_pos (show (x.oldShape 0).val = x.old 0 from rfl)]
    rw [base]
    exact ColumnInput.initial_factors (x.start hj) x.seed
  | succ i ih =>
    have old : Valid (dualSign (g.sign (col j))) (x.old i) (x.old (i+1)) := by
      rw [← signs i hi j hj]
      exact (x.oldLink hi).1
    have step := (ih (Nat.le_of_lt hi)).push (R := x.oldShape (i+1)) (s := g.sign (col j))
      (x.oldLen hi) old (h := x.active i) (x.fit hj hi)
    have ext : (g.rowWave x.old (i+1) (B := x.oldShape (i+1))) =
        ColumnInput.extend (K := x.oldShape i) (R := x.oldShape (i+1)) (x.oldLen hi) old
          (g.rowWave x.old i) := by
      funext Y
      have e := rowWave_extend (A := x.oldShape i) g x.old i Y
        (x.oldLen hi) (x.oldLink hi).1 rfl rfl
      clear step
      revert old
      rw [← signs i hi j hj]
      exact fun _ => e
    rw [ext,history,signs i hi j hj]
    exact step

theorem launch_factor (empty : g.right = ⊥) (Q : Tableau (x.oldShape r))
    (b : Young.Cut.Mask (x.old r).card (g.capacity (col j))) (l : Label (x.old r).card) :
    x.launch signs hj Q b l = x.assignment signs hj b *
      Young.Cut.atRight Q (g.rowWave x.old r) l :=
  (x.history_factors signs hj empty le_rfl).prepare (x.length_eq signs hj) _ Q b l

end ColumnStart
end Fourier.RectangleSchedule.Geometry
