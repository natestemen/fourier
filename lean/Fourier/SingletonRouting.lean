import Fourier.SingletonAssignments

/-!
# Tracking an individual hit through the deletion registers

At a straight seam, earlier names have become the consecutive ranks
of their occupied rows. Later names are still the column numbers.
The next mask inserts the current name into its row and preserves
every earlier row. Composing the physical masks therefore recovers
the permutation indicated by the table in the row-image convention.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Edge Geometry DiagramWindow Contents Strip Young Young.SignedInduction

variable {m n M i j k t l d : ℕ} {s : Orientation}

/-- Extend by the identity so that changes of the public rank do not
need extra casts in the routing invariant. -/
def image (p : GroupN m) (i : ℕ) : ℕ := if hi : i < m then (p ⟨i,hi⟩).val else i

theorem image_at (p : GroupN m) (a : Fin m) : image p a.val = (p a).val := by
  rw [image,dif_pos a.isLt]

theorem image_recast (e : m = n) (p : GroupN m) (i : ℕ) :
    image (Stream.recast e p) i = image p i := by subst n; rfl

theorem image_mul (p q : GroupN m) (i : ℕ) :
    image (p * q) i = image p (image q i) := by
  by_cases hi : i < m
  · let u : Fin m := ⟨i,hi⟩
    exact (image_at (p*q) u).trans ((image_at p (q u)).symm.trans
      (congrArg (image p) (image_at q u).symm))
  · simp [image,hi]

theorem image_embed (p : GroupN m) (l i : ℕ) : image (Prefix.embed p l) i = image p i := by
  by_cases hi : i < m
  · let u : Fin m := ⟨i,hi⟩
    exact (image_at _ (u.castAdd l)).trans ((congrArg Fin.val (Prefix.embed_cast p l u)).trans
      (image_at p u).symm)
  · rw [image,image,dif_neg hi]
    split
    · rw [Prefix.embed_suffix _ _ (not_lt.mp hi)]
    · rfl

theorem image_join (e : d = k+l) (a : Young.Cut.Mask (m+k) l) (b : Young.Cut.Mask m k) :
    image (Young.Cut.base (Young.Cut.spliceAt m e (a,b))) t =
      image (Young.Cut.base a) (image (Young.Cut.base b) t) := by
  subst d
  change image (Young.Cut.base (Young.Cut.splice m k l (a,b))) t = _
  rw [Young.Cut.base_splice,image_recast,image_mul,image_embed]

theorem image_end {a : Young.Cut.Mask m k} (e : k = 0) :
    image (Young.Cut.base a) t = t := by
  subst k
  change image (1 : GroupN m) t = _
  rw [image]
  split <;> rfl

theorem image_deleted (p : GroupN n) (t : ℕ) :
    image (Young.Cut.base (deleted s n p)) t = image p t := by
  have aux {u v N : ℕ} (hu : u = 0) (e : N = u+v) (p : GroupN N) :
      image (Young.Cut.base (Young.Cut.deletions hu e p)) t = image p t := by
    subst N u
    let z := (Young.Cut.pack 0 v).symm p
    have h : Young.Cut.base z.1 = p := by
      have b : z.2 = 1 := Subsingleton.elim _ _
      rw [Young.Cut.base,← b]
      exact (Young.Cut.pack 0 v).apply_symm_apply p
    exact congrArg (fun q => image q t) h
  refine (aux (rank_empty (g := grid s) rfl) ((grid s).rank_rest (Nat.zero_le n))
    (groupEquiv s n p)).trans ?_
  exact (show ∀ m (e : n = m), image (Equiv.cast (congrArg GroupN e) p) t = image p t by
    rintro _ rfl; rfl) _ (rank_eq s n).symm

variable (x : (grid s).ColumnStart n n j) (hj : j < n)

private theorem source_row {u : ℕ} (ht : t < (x.old u).card) :
    ∃ a < u, (x.old a).card ≤ t ∧ t < (x.old (a+1)).card := by
  induction u with
  | zero =>
    rw [x.old_empty rfl] at ht
    exact (Nat.not_lt_zero _ ht).elim
  | succ u ih =>
    by_cases e : t < (x.old u).card
    · obtain ⟨a,ha,h⟩ := ih e
      exact ⟨a,by omega,h⟩
    · exact ⟨u,by omega,le_of_not_gt e,ht⟩

def InRow (x : (grid s).ColumnStart n n j) (i t : ℕ) : Prop :=
  ((x.old i).card ≤ t ∧ t < (x.old (i+1)).card) ∨
    t = (x.old n).card ∧ booked x.bits (i,j) = 1

include hj in
theorem preserve_hit (p : GroupN (x.count n)) (hp : Preserves x n p) (hi : i < n)
    (row : InRow x i t) : x.count i ≤ image p t ∧ image p t < x.count (i+1) := by
  have cap : x.count n = (x.old n).card + 1 := x.length_eq (signs s n) hj
  rcases row with ⟨lo,up⟩|⟨rfl,hit⟩
  · have bound : (x.old (i+1)).card ≤ x.count n :=
      (x.fit hj hi).trans (x.count_mono hi)
    let u : Fin (x.count n) := ⟨t,up.trans_le bound⟩
    exact (show x.count i ≤ image p u.val ∧ image p u.val < x.count (i+1) by
      rw [image_at]
      exact hp i hi u lo up)
  · have gap : x.count i < x.count (i+1) := by
      rw [ColumnStart.count,x.active_eq hi,hit]
      omega
    let z : Fin (x.count n) := ⟨x.count i,gap.trans_le (x.count_mono hi)⟩
    let u := p.symm z
    have hz : (p u).val = x.count i := congrArg Fin.val (p.apply_symm_apply z)
    have hu : u.val = (x.old n).card := by
      by_contra ne
      have lt : u.val < (x.old n).card := by omega
      obtain ⟨a,ha,lo,up⟩ := source_row x lt
      have ⟨low,high⟩ := hp a ha u lo up
      rcases lt_trichotomy a i with before | same | after
      · have := x.count_mono (show a+1 ≤ i from before)
        omega
      · subst a
        have h := active_le x hj hi
        rw [x.active_eq hi,hit] at h
        rw [x.oldLen hi] at up
        omega
      · have := x.count_mono (show i+1 ≤ a from after)
        omega
    rw [← hu,image_at,hz]
    exact ⟨le_rfl,gap⟩


private theorem rebase_image (e : m = M) (f : Young.Cut.Mask m 1 → ℂ)
    (b : Young.Cut.Mask M 1) (nz : rebase e f b ≠ 0) :
    ∃ a, f a ≠ 0 ∧ image (Young.Cut.base b) = image (Young.Cut.base a) := by
  subst M
  exact ⟨b,nz,rfl⟩

theorem assigned_interval (b : Young.Cut.Mask (x.old n).card 1)
    (nz : x.assignment (signs s n) hj b ≠ 0) (hi : i < n) (row : InRow x i t) :
    x.count i ≤ image (Young.Cut.base b) t ∧ image (Young.Cut.base b) t < x.count (i+1) := by
  obtain ⟨p,ev,inc,hp⟩ := history_perm x hj le_rfl
  let len := x.length_eq (signs s n) hj
  have he : Young.Cut.readMask len p = b := by
    by_contra ne
    apply nz
    rw [ColumnStart.assignment,Law.mask,ev]
    change (Young.Cut.assignment s (Young.Cut.readMask len p) b : ℂ) = 0
    erw [single_assignment,if_neg ne,Complex.ofReal_zero]
  erw [← he,Young.Cut.base_readMask len p inc,image_recast]
  exact preserve_hit x hj p hp hi row

variable (X : (grid s).Seam n n j)

theorem first_interval (b : (grid s).Slots j) (nz : firstMask (signs s n) hj X b ≠ 0)
    (hi : i < n) (row : InRow ((grid s).openSeam n hj X) i t) :
    ((grid s).openSeam n hj X).count i ≤ image (Young.Cut.base b) t ∧
    image (Young.Cut.base b) t < ((grid s).openSeam n hj X).count (i+1) := by
  let Y := (grid s).openSeam n hj X
  obtain ⟨a,ha,e⟩ := rebase_image (Y.rank_eq hj) (Y.assignment (signs s n) hj) b nz
  erw [e]
  exact assigned_interval Y hj a ha hi row

/-- An active source is named by its rank in the processed rows. A
future source is named by the actual column in the pending table. -/
def Assigned (X : (grid s).Seam n n j) (i t : ℕ) : Prop :=
  ((X.shape (n-i+j)).card ≤ t ∧ t < (X.shape (n-(i+1)+j)).card) ∨
    ∃ h : (i,t) ∈ remainingColumns n n j, X.bits ⟨(i,t),h⟩ = true

theorem next_assigned {Z : (grid s).Seam n n (j+1)}
    (e : Unchanged n (column n j) ((grid s).openSeam n hj X) Z)
    (b : (grid s).Slots j) (nz : firstMask (signs s n) hj X b ≠ 0)
    (hi : i < n) (h : Assigned X i t) : Assigned Z i (image (Young.Cut.base b) t) := by
  let Y := (grid s).openSeam n hj X
  have go (here : InRow Y i t) : Assigned Z i (image (Young.Cut.base b) t) := by
    left
    have a := first_interval hj X b nz hi here
    rw [← e.emitted_size hi.le,← e.emitted_size hi] at a
    exact a
  rcases h with ⟨lo,up⟩ | ⟨ht,bit⟩
  · exact go (Or.inl (by simpa only [Y,Seam.row_shapes] using And.intro lo up))
  · have hmem : (i,t) ∈ column n j ++ remainingColumns n n (j+1) :=
      (remaining_step n hj) ▸ ht
    have marked : Y.bits ⟨_,hmem⟩ = true := (openSeam_bits X hj (i,t) hmem).trans bit
    rcases List.mem_append.mp hmem with cur | later
    · have htj : t = j := (mem_column.mp cur).2
      subst t
      apply go
      right
      refine ⟨((Y.rank_eq hj).trans (rank_eq s j)).symm,?_⟩
      rw [booked,dif_pos hmem,if_pos marked]
    · have lt : j < t := later_col later
      have late : ¬ t < (grid s).rank j + (grid s).capacity (col j) := by
        rw [rank_eq]
        exact not_lt.mpr lt
      rw [image,dif_neg late]
      exact Or.inr ⟨later, (e.bits ⟨(i,t),later⟩).symm.trans marked⟩

theorem end_size (X : (grid s).Seam n n n) (hi : i ≤ n) :
    (X.shape (n-i+n)).card = i := by
  induction i with
  | zero =>
    rw [Nat.sub_zero,seam_empty X (by rfl) (n+n) le_rfl]
    rfl
  | succ i ih =>
    have h := (X.link _ _ (seam_row n n hi)).2
    rw [show n-(i+1)+n+1=n-i+n by omega] at h
    have no : pending Prod.fst i X.bits = 0 := by
      unfold pending
      simp [remainingColumns]
    simpa only [hits,no,Nat.add_zero,ih (by omega)] using h

theorem future_image {j t : ℕ} (le : j ≤ n) (X : (grid s).Seam n n j)
    (p : (grid s).Pending n j) (nz : future (signs s n) le X p ≠ 0) (hi : i < n)
    (h : Assigned X i t) : image (Young.Cut.base p) t = i := by
  rcases le.eq_or_lt with e|lt
  · subst j
    rw [image_end (a := p) ((grid s).rest_end n)]
    rcases h with ⟨lo,up⟩|⟨ht,_⟩
    · rw [end_size X hi.le] at lo
      rw [end_size X hi] at up
      omega
    · simp [remainingColumns] at ht
  · obtain ⟨⟨a,b⟩,rfl⟩ := ((grid s).joinMask lt).surjective p
    rw [future_first] at nz
    erw [joinMask,image_join ((grid s).rest_step lt) a b]
    exact future_image (j := j+1) lt (following (signs s n) lt X) a (left_ne_zero_of_mul nz) hi
      (next_assigned lt X (following_unchanged (signs s n) lt X) b (right_ne_zero_of_mul nz) hi h)
termination_by n-j
decreasing_by omega


/-- Read the binary matching in ordinary zero-based row and column names. -/
def marked (T : Inputs s n) (a b : Fin n) : Bool :=
  T.val ⟨(a.val,b.val),mem_cells.mpr ⟨a.isLt,b.isLt⟩⟩

theorem selected_image (T : Inputs s n) (a b : Fin n) (h : marked T a b = true) :
    selected T b = a := by
  let X := tableStart (g := grid s) rfl rfl n n T
  have hmem : (a.val,b.val) ∈ remainingColumns n n 0 := by
    simpa [remainingColumns,cells,List.range_eq_range'] using
      (show (a.val,b.val) ∈ cells n n from mem_cells.mpr ⟨a.isLt,b.isLt⟩)
  have active : Assigned X a.val b.val := by
    refine Or.inr ⟨hmem,?_⟩
    change ((grid s).firstSeam n n ((tableEquiv (g := grid s) rfl rfl n n).symm T)).bits _ = _
    rw [firstSeam,transport_bits]
    exact h
  have nz : future (signs s n) (Nat.zero_le n) X (deleted s n (selected T)) ≠ 0 := by
    change W T (selected T) ≠ 0
    rw [selected_one]
    exact one_ne_zero
  have e := future_image (Nat.zero_le n) X _ nz a.isLt active
  rw [image_deleted,image_at] at e
  exact Fin.ext e

theorem column_hit (T : Inputs s n) (b : Fin n) : ∃ a, marked T a b = true := by
  have nz : pending Prod.snd b.val T.val ≠ 0 := by
    rw [T.property.2 _ b.isLt]
    exact one_ne_zero
  obtain ⟨c,_,hc⟩ := Finset.exists_ne_zero_of_sum_ne_zero nz
  split at hc
  · rename_i hm
    split at hc
    · rename_i h
      obtain ⟨e,bit⟩ := h
      refine ⟨⟨c.1,(mem_cells.mp hm).1⟩,?_⟩
      have he : (c.1,b.val) = c := Prod.ext rfl e.symm
      exact (congrArg T.val (Subtype.ext he)).trans bit
    · contradiction
  · contradiction

theorem marked_iff (T : Inputs s n) (a b : Fin n) :
    marked T a b = true ↔ selected T b = a := by
  refine ⟨selected_image T a b,fun ha => ?_⟩
  obtain ⟨c,hc⟩ := column_hit T b
  have h := (selected_image T c b hc).symm.trans ha
  rwa [← h]

/-- The chronological equivalence takes a permutation to its usual
permutation matrix, with columns as sources and rows as images. -/
theorem inputs_iff (p : GroupN n) (a b : Fin n) :
    marked (inputs s n p) a b = true ↔ p b = a := by
  rw [marked_iff, show selected (inputs s n p) = p from (inputs s n).symm_apply_apply p]

theorem input_bits (s : Orientation) (p : GroupN n) :
    tableIndex n n (inputs s n p).val = fun u => decide (p u.2 = u.1) := by
  funext u
  change marked (inputs s n p) u.1 u.2 = _
  exact Bool.eq_iff_iff.mpr ((inputs_iff p _ _).trans decide_eq_true_iff.symm)

theorem table_of_bits (T : Inputs s n) (p : GroupN n)
    (eq : ∀ a b, marked T a b = true ↔ p b = a) : T = inputs s n p := by
  apply selected_injective
  rw [show selected (inputs s n p) = p from (inputs s n).symm_apply_apply p]
  exact Equiv.ext fun b => selected_image T _ b ((eq _ _).mpr rfl)

end Fourier.RectangleSchedule.UnitGrid
