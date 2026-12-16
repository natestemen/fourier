import Fourier.OpenCore

/-!
# The shared endpoint inverse for an entire open rectangle

The column chain uses only the unmatched slots. Its total endpoint
transform is a single ordinary reversal, even when the table contains
internal matches. The exterior positions enter solely through an
explicit product of column placement kernels on deletion masks.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry
open Contents Young Young.StripSeed DiagramWindow Edge
variable {r q i j u m n k : ℕ} {g : Geometry}

namespace ColumnStart
variable (x : g.ColumnStart r q j) (s : g.Opposite r q) (hj : j < q)

def shuffleAt {K R : YoungDiagram} (ek : K = x.old 0) (er : R = x.live) :
    Young.Cut.Mask K.card (R.card - K.card) → g.Slots j → ℂ := by
  subst K R
  exact fun a => rebase (x.rank_eq hj) (x.shuffle s hj a)

private theorem rebase_eq {m n k : ℕ} (e : m = n) (v : Young.Cut.Mask m k → ℂ)
    (a : Young.Cut.Mask n k) : rebase e v a = v (e.symm ▸ a) := by subst n;rfl

theorem shuffle_step {K R : YoungDiagram} (ek : K = x.old 0) (er : R = x.live)
    (e : R.card = K.card + (R.card - K.card)) (z : Root)
    (w : Fill K → ℂ) (w' : Fill R → ℂ) (v : Valid (g.sign (col j)) K R)
    (he : w' = ColumnInput.extend (K := ⟨K,rfl⟩) (R := ⟨R,rfl⟩) e v w)
    (b : g.Slots j) :
    paired K (fun d T => rebase (x.rank_eq hj) (x.assignAt s hj z ⟨d,T⟩) b) w =
      ∑ a, x.shuffleAt s hj ek er a b • Young.Cut.reverseAt e (paired R z w') a := by
  subst K R w'
  simp only [shuffleAt,rebase_eq]
  exact x.split_pair s hj z w _

end ColumnStart

namespace Inbound

variable (x : g.OpenInput r q)

/-- The reduced column chain begins at the valley. -/
def chain (j : ℕ) := x.shape (r+j)

theorem valid (hj : j < q) :
    Valid (g.sign (col j)) (chain x j) (chain x (j+1)) := by
  have h : (initial r q)[r+j]? = some (col j) := by
    rw [initial,List.getElem?_append_right (by simp [rows])]
    simp [rows,cols,hj]
  simpa only [chain,Nat.add_assoc] using (x.link (r+j) _ h).1

theorem final : chain x q = g.right := by
  apply x.finish
  simp [initial,rows,cols]

theorem mono (hij : i ≤ j) (hj : j ≤ q) : (chain x i).card ≤ (chain x j).card := by
  induction j, hij using Nat.le_induction with
  | base => rfl
  | succ j h ih => exact (ih (by omega)).trans (size_le (valid x hj).le)

def left (j : ℕ) := g.right.card - (chain x j).card

def old (j : ℕ) := (chain x (j+1)).card - (chain x j).card

theorem length (hj : j ≤ q) : g.right.card = (chain x j).card + left x j := by
  have h := mono x hj le_rfl
  rw [final] at h
  exact (Nat.add_sub_of_le h).symm

theorem advance (hj : j < q) :
    (chain x (j+1)).card = (chain x j).card + old x j :=
  (Nat.add_sub_of_le (mono x (Nat.le_succ j) hj)).symm

theorem step (hj : j < q) : left x j = old x j + left x (j+1) := by
  have := length x hj.le
  have := length x (show j+1 ≤ q from hj)
  have := advance x hj
  omega

def Fits (y : g.Seam r q j) := ∀ t, j ≤ t → chain x t = y.shape (r+t)

theorem initialFits : Fits x (g.firstSeam r q x) := by
  intro t _
  unfold firstSeam
  rw [transport_shapes]
  rfl


variable {x} {y : g.Seam r q j}

theorem Fits.next (h : Fits x y) (s : g.Opposite r q) (hj : j < q) :
    Fits x (following s hj y) := by
  intro t ht
  rw [← ((unchanged_column _ _).mp (following_unchanged s hj y)).2 (r+t)
    (Or.inr (by omega)),openSeam_shape]
  exact h t (by omega)

theorem Fits.low (h : Fits x y) (hj : j < q) :
    chain x j = (g.openSeam r hj y).old 0 := by
  rw [ColumnStart.old,Nat.sub_zero,openSeam_shape,h j le_rfl]

theorem Fits.high (h : Fits x y) (hj : j < q) :
    chain x (j+1) = (g.openSeam r hj y).live := by
  rw [ColumnStart.live,openSeam_shape,Nat.add_assoc,h (j+1) (by omega)]

variable (s : g.Opposite r q) (x : g.OpenInput r q)

abbrev Short (j : ℕ) := Young.Cut.Mask (chain x j).card (left x j)
abbrev Part (j : ℕ) := Young.Cut.Mask (chain x j).card (old x j)

def combine (hj : j < q) : Short x (j+1) × Part x j ≃ Short x j :=
  Young.Cut.chainJoin (advance x hj) (step x hj)

def atom (hj : j < q) (y : g.Seam r q j) (h : Fits x y) : Part x j → g.Slots j → ℂ :=
  (g.openSeam r hj y).shuffleAt s hj (h.low hj) (h.high hj)

def scatter : {j : ℕ} → (y : g.Seam r q j) → Fits x y → Short x j → g.Pending q j → ℂ
  | j, y, h, a, b =>
    if hj : j < q then
      let p := (combine x hj).symm a
      let z := (g.joinMask hj).symm b
      atom s x hj y h p.2 z.2 *
        scatter (following s hj y) (h.next s hj) p.1 z.1
    else 1
termination_by j _ _ _ _ => q-j
decreasing_by omega

theorem scatter_step (hj : j < q) (h : Fits x y)
    (a : Short x (j+1)) (b : Part x j) (c : g.Pending q (j+1)) (d : g.Slots j) :
    scatter s x y h (combine x hj (a,b)) (g.joinMask hj (c,d)) =
      atom s x hj y h b d * scatter s x _ (h.next s hj) a c := by
  rw [scatter,dif_pos hj,Equiv.symm_apply_apply,Equiv.symm_apply_apply]

def wave (w : Root) (j : ℕ) : Fill (chain x j) → ℂ :=
  g.byColumn.chainAmp (chain x) j w

def terminal (z w : Root) := paired g.right z (g.byColumn.chainAmp (chain x) q w)

theorem paired_step (hj : j < q) (h : Fits x y) (z w : Root) (b : g.Slots j) :
    paired (chain x j) (nextRoot s z hj y b) (wave x w j) =
      ∑ a, atom s x hj y h a b • Young.Cut.reverseAt (advance x hj)
        (paired (chain x (j+1)) z (wave x w (j+1))) a := by
  refine (g.openSeam r hj y).shuffle_step s hj (h.low hj) (h.high hj) (advance x hj)
    z _ _ (valid x hj) ?_ b
  funext Z
  exact chain_extend (A := ⟨chain x j,rfl⟩) (B := ⟨chain x (j+1),rfl⟩) g.byColumn
    (chain x) j w Z (advance x hj) (valid x hj) rfl rfl (mono x (Nat.zero_le _) hj.le)


private theorem reverse_empty {K R : YoungDiagram} (eq : K = R) {d : ℕ}
    (e : R.card = K.card + d) (z : Root)
    (f : {m : ℕ} → {A : Shape m} → Tableau A → ℂ) :
    paired K z f = ∑ a, Young.Cut.reverseAt e (paired R z f) a := by
  subst R
  have hd : d = 0 := by omega
  subst d
  change _ = ∑ _ : Unit, paired K z f
  simp

/-- Exact factorization into the signed routing coefficients and one
common inverse on the old endpoint. It holds with arbitrary correlated
left and right coefficient functions. -/
theorem factor (z w : Root) {j : ℕ} (hj : j ≤ q) (y : g.Seam r q j)
    (h : Fits x y) (b : g.Pending q j) :
    paired (chain x j) (openFuture s z hj y b) (wave x w j) =
      ∑ a, scatter s x y h a b • Young.Cut.reverseAt (length x hj) (terminal x z w) a := by
  rcases hj.eq_or_lt with e | lt
  · subst j
    have one (a) : scatter s x y h a b = 1 := by rw [scatter,dif_neg (lt_irrefl q)]
    simp only [one,one_smul,openFuture_end]
    exact reverse_empty (final x) (length x le_rfl) z (g.byColumn.chainAmp (chain x) q w)
  obtain ⟨⟨c,d⟩,rfl⟩ := (g.joinMask lt).surjective b
  rw [openFuture_first,paired_step s x lt h,
    factor (j := j+1) z w lt _ (h.next s lt) c]
  simp only [Young.Cut.reverseAt_sum,Finset.sum_apply,Pi.smul_apply,Finset.smul_sum]
  conv_rhs => rw [← Equiv.sum_comp (combine x lt),Fintype.sum_prod_type,Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro a _
  apply Finset.sum_congr rfl
  intro p _
  rw [scatter_step,smul_smul,combine,Young.Cut.reverseAt_join _ _ _ (length x lt)]
termination_by q-j
decreasing_by omega


open Young.SignedInduction EndSpace

theorem wave_zero (Q : Fill (chain x 0)) : wave x (singleRoot Q) 0 = Pi.single Q 1 := by
  funext V
  rw [wave,chainAmp,rowWave,if_pos rfl,one_mul]
  rw [origin_eq _ _ le_rfl,take_full,singleRoot_eq,Pi.single_apply]

def routing : Short x 0 → g.Pending q 0 → ℂ :=
  scatter s x _ (initialFits x)

def columnState (Q : Fill (chain x 0)) : Fill g.right → ℂ :=
  g.byColumn.chainAmp (chain x) q (singleRoot Q)

def core (T : Fill g.right) (Q : Fill (chain x 0))
    (a : Short x 0) (V : Fill (chain x 0)) : ℂ :=
  Young.Cut.reverseAt (length x (Nat.zero_le q))
    (paired g.right (singleRoot T) (columnState x Q)) a ⟨_,V,Q⟩

theorem delayed_eq (T : Fill g.right) (Q V : Fill (chain x 0)) (b : g.Pending q 0) :
    delayed s T x b (chain x 0).card ⟨_,V⟩ =
      ∑ a, routing s x a b * core x T Q a V := by
  have h := congrFun (factor s x (singleRoot T) (singleRoot Q)
    (Nat.zero_le q) _ (initialFits x) b) ⟨_,V,Q⟩
  rw [paired,wave_zero,paired_apply,Pi.single_eq_same,mul_one] at h
  simpa only [Finset.sum_apply,Pi.smul_apply,smul_eq_mul] using h

theorem old_prefix {F : ℕ → YoungDiagram} {B : Shape n} (P : Tableau B)
    (nz : g.rowWave F i P ≠ 0) :
    ∃ V : Fill (F 0), address P (F 0).card = ⟨_,⟨_,V⟩⟩ := by
  induction i generalizing n with
  | zero =>
    have e : B.val = F 0 := by
      by_contra ne
      exact nz (rowWave_other _ _ _ _ ne)
    obtain ⟨D,hd⟩ := B
    change D = F 0 at e
    subst D n
    exact ⟨P,by rw [address_eq P le_rfl,take_full]⟩
  | succ i ih =>
    rw [rowWave] at nz
    split at nz
    · split at nz
      · rename_i le
        obtain ⟨V,hV⟩ := ih (take P le).2 (left_ne_zero_of_mul nz)
        have hm := congrArg Sigma.fst hV
        change min (F 0).card (F i).card = (F 0).card at hm
        have low := min_eq_left_iff.mp hm
        rw [address_eq _ low,RowPath.take_take P low le] at hV
        exact ⟨V,by rw [address_eq P (low.trans le)];exact hV⟩
      · contradiction
    · contradiction

theorem decompose {F : ℕ → YoungDiagram} {B : Shape n} (P : Tableau B) (z : Root) :
    g.chainAmp F i z P = ∑ V : Fill (F 0),
      g.chainAmp F i (singleRoot V) P * z (F 0).card ⟨_,V⟩ := by
  by_cases e : g.rowWave F i P = 0
  · simp [chainAmp,e]
  obtain ⟨V,hV⟩ := old_prefix P e
  simp only [chainAmp,origin]
  rw [hV]
  simp [singleRoot_eq]

/-- In the actual entry the first endpoint is transported by the
common inverse. The other one is copied unchanged, and the incoming
row tableau contributes its old strip coefficient. -/
theorem entry_expansion (T : Fill g.right) (U P Z : Fill g.left) (Q : Fill (chain x 0))
    (b : g.Pending q 0) :
    entry s ((T,U),x) (b,⟨_,P,Z⟩) =
      (∑ V : Fill (chain x 0), g.chainAmp (inputRows x) r (singleRoot V) P *
        ∑ a, routing s x a b * core x T Q a V) * if Z = U then 1 else 0 := by
  have h := decompose (g := g) (i := r) (F := inputRows x) P (delayed s T x b)
  rw [entry_factor]
  refine congrArg (· * _) (Eq.trans h ?_)
  exact Finset.sum_congr rfl fun V _ => congrArg (_ * ·) (delayed_eq s x T Q V b)

end Inbound
end Fourier.RectangleSchedule.Geometry
