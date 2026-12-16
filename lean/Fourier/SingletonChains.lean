import Fourier.RectangleProjection

/-!
# A singleton chain is exactly a tableau

Each side of a square of unit capacities has one cell per strip. A
tableau specifies all its own prefixes. Their one-letter signed strip
coefficients are one for either orientation, fixing both endpoint phases.
-/

noncomputable section
open scoped Classical ComplexConjugate

namespace Fourier.RectangleSchedule.UnitGrid

open Edge Geometry DiagramWindow Contents Strip Young Young.StripSeed Young.SignedInduction
open Young.PieriDetour Triangular

def grid (s : Orientation) : Geometry where
  left := ⊥
  right := ⊥
  capacity _ := 1
  sign
    | row _ => dualSign s
    | col _ => s

variable {m n i : ℕ} {A : Shape m} {B : Shape n} (s : Orientation)

theorem signs (n : ℕ) : (grid s).Opposite n n := fun _ _ _ _ => rfl

theorem rank_eq (n : ℕ) : (grid s).rank n = n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [Geometry.rank,ih];rfl

abbrev Inputs (s : Orientation) (n : ℕ) := (grid s).Table n n
abbrev Outputs (s : Orientation) (n : ℕ) := (grid s).Both n n

def labelEquiv (n : ℕ) : Label n ≃ Label ((grid s).rank n) :=
  Equiv.cast (congrArg Label (rank_eq s n).symm)

def groupEquiv (n : ℕ) : GroupN n ≃ GroupN ((grid s).rank n) :=
  Equiv.cast (congrArg GroupN (rank_eq s n).symm)

theorem adds_valid {R S : YoungDiagram} {p : Contents.Cell} (a : Adds R S p) :
    Valid s R S := by
  have one {u : Contents.Cell} (h : u ∈ S) (f : u ∉ R) : u = p := by
    change u ∈ S.cells at h
    rw [a.cells,Finset.mem_insert] at h
    exact h.resolve_right f
  cases s with
  | vertical =>
    exact ⟨a.le,fun _ _ _ h f k e => congrArg Prod.snd ((one h f).trans (one k e).symm)⟩
  | horizontal =>
    exact ⟨a.le,fun _ _ _ h f k e => congrArg Prod.fst ((one h f).trans (one k e).symm)⟩

def path (Y : Tableau B) (i : ℕ) := if h : i ≤ n then (take Y h).1.val else B.val

theorem path_at (Y : Tableau B) (hi : i ≤ n) : path Y i = (take Y hi).1.val := by
  rw [path,dif_pos hi]

theorem path_full (Y : Tableau B) : path Y n = B.val := by rw [path_at Y le_rfl,take_full]

theorem path_adds (Y : Tableau B) (hi : i < n) :
    Adds (path Y i) (path Y (i+1)) (Y.box ⟨i,hi⟩) := by
  rw [path_at Y hi.le,path_at Y hi]
  exact take_adds Y hi

theorem path_empty (Y : Tableau B) : path Y 0 = ⊥ := by
  rw [path_at Y (Nat.zero_le n)]
  exact YoungDiagram.ext (Finset.card_eq_zero.mp (take Y (Nat.zero_le n)).1.property)

def oneChain (axis : ℕ → Edge) (Y : Tableau B) : (grid s).Chain ⊥ axis n where
  shape := path Y
  root := path_empty Y
  tail i hi := by
    rcases hi.eq_or_lt with h | h
    · rw [← h]
    · rw [path_full,path,dif_neg h.not_ge]
  strip i hi := ⟨adds_valid _ (path_adds Y hi),(path_adds Y hi).card⟩

def chainsOf (l : Label n) : Outputs s n where
  image := oneChain s row l.2.1
  domain := oneChain s col l.2.2
  tip := (path_full l.2.1).trans (path_full l.2.2).symm

theorem one_atom (V : Tableau A) (Y : Tableau B) (len : n = m+1)
    (v : Valid s A.val B.val) (ext : Extends V Y) : rowAtom s V Y = 1 := by
  obtain ⟨τ,legal,h⟩ := ordered_surjective v len V Y ext
  rw [rowAtom_eq V Y v len,← h,ordered_coeff v len V τ legal]
  have eq : τ = 1 := Subsingleton.elim _ _
  rw [eq]
  cases s <;> simp [Orientation.coeff,H,Triangular.V,root,factor]

theorem path_wave (g : Geometry) (Y : Tableau B) :
    g.rowWave (path Y) n Y = 1 := by
  induction n with
  | zero => rw [rowWave,if_pos (path_full Y).symm]
  | succ n ih =>
    let h : n ≤ n+1 := Nat.le_succ n
    let T := take Y h
    have sem : (path Y n).card = n := by rw [path_at Y h]; exact T.1.property
    have step : g.rowWave (path Y) (n+1) Y =
        g.rowWave (path Y) n T.2 * rowAtom (g.sign (row n)) T.2 Y := by
      rw [rowWave,if_pos (path_full Y).symm,sem,dif_pos h]
    have v : Valid (g.sign (row n)) T.1.val B.val := by
      have d := path_adds Y (lt_add_one n)
      rw [path_at Y h,path_full] at d
      exact adds_valid _ d
    have prev : g.rowWave (path Y) n T.2 = g.rowWave (path T.2) n T.2 := by
      refine wave_congr g (fun i hi => ?_) _
      rw [path_at Y (hi.trans h),path_at T.2 hi]
      exact congrArg (fun u : Young.SignedInduction.Path i => u.1.val)
        (RowPath.take_take Y hi h).symm
    rw [step,prev,ih,one_atom _ T.2 Y rfl v (take_extends _ _),one_mul]


private theorem cast_pair {k : ℕ} (e : n = k) (g : Geometry) (F G : ℕ → YoungDiagram)
    (r q : ℕ) (l : Label n) :
    g.pairWave F G r q (Equiv.cast (congrArg Label e) l) = g.pairWave F G r q l := by
  subst k
  rfl

theorem chain_entry (l : Label n) :
    chainWave (chainsOf s l) (labelEquiv s n l) = 1 := by
  let g := grid s
  let B := chainsOf s l
  let y := (chainsEquiv g n n).symm B
  let z := (g.lastSeam n n).symm y
  have hy : z.shape = B.path := by
    have hf := transport_shapes (g := g)
      (show seam n n n = finalPath n n by simp [seam,finalPath])
      (show remainingColumns n n n = [] by simp [remainingColumns]) z
    change (g.lastSeam n n z).shape = z.shape at hf
    dsimp only [z] at hf
    rw [Equiv.apply_symm_apply] at hf
    exact hf.symm
  change g.pairWave (fun i => z.shape (n-i+n)) z.shape n n (labelEquiv s n l) = 1
  rw [hy,labelEquiv,cast_pair (rank_eq s n).symm,pairWave]
  have rows : (fun i => B.path (n-i+n)) = path l.2.1 := by
    funext i
    rw [Nat.add_comm]
    exact B.image_at i
  have cols : g.byColumn.rowWave B.path n l.2.2 =
      g.byColumn.rowWave (path l.2.2) n l.2.2 := by
    apply wave_congr
    intro t ht
    have hd := B.domain_at t
    rw [min_eq_left ht] at hd
    exact hd
  rw [rows,colWave,cols,path_wave,path_wave,mul_one]

theorem unit_hit {I : Type} [Fintype I] [DecidableEq I] (f : I → ℂ) (x : I)
    (norm : (∑ y, conj (f y) * f y) = 1) (one : f x = 1) :
    f = Pi.single x 1 := by
  have mass : ∑ y, Complex.normSq (f y) = 1 := by
    apply Complex.ofReal_injective
    rw [Complex.ofReal_sum,Complex.ofReal_one]
    simpa only [Complex.normSq_eq_conj_mul_self] using norm
  rw [← Finset.sum_erase_add _ _ (Finset.mem_univ x),one,Complex.normSq_one,
    add_eq_right] at mass
  funext y
  by_cases h : y = x
  · subst y
    simpa using one
  · rw [Pi.single_eq_of_ne h]
    exact Complex.normSq_eq_zero.mp ((Finset.sum_eq_zero_iff_of_nonneg
      (fun i _ => Complex.normSq_nonneg (f i))).mp mass y (by simpa using h))

theorem chain_delta (l : Label n) :
    chainWave (chainsOf s l) = Pi.single (labelEquiv s n l) 1 := by
  have e := chainWave_orthogonal (g := grid s) rfl rfl (chainsOf s l) (chainsOf s l)
  rw [if_pos rfl] at e
  exact unit_hit _ _ e (chain_entry s l)

theorem chains_bijective (n : ℕ) : Function.Bijective (chainsOf s (n := n)) := by
  constructor
  · intro l u e
    have h := chain_entry s l
    rw [e,chain_delta,Pi.single_apply] at h
    exact (labelEquiv s n).injective (of_not_not fun h' => zero_ne_one ((if_neg h').symm.trans h))
  · intro B
    have o := chainWave_orthogonal (r := n) (q := n) (g := grid s) rfl rfl
    obtain ⟨t,_,ht⟩ := Finset.exists_ne_zero_of_sum_ne_zero
      (show (∑ l, conj (chainWave B l) * chainWave B l) ≠ 0 by rw [o,if_pos rfl]; exact one_ne_zero)
    obtain ⟨l,rfl⟩ := (labelEquiv s n).surjective t
    refine ⟨l,?_⟩
    by_contra h
    have eq := o (chainsOf s l) B
    rw [if_neg h,chain_delta,Fintype.sum_eq_single (labelEquiv s n l)] at eq
    · have hz : chainWave B (labelEquiv s n l) = 0 := by simpa using eq
      exact ht (by rw [hz,mul_zero])
    · intro u ne
      simp [ne]

def outputs (n : ℕ) : Label n ≃ Outputs s n :=
  Equiv.ofBijective (chainsOf s) (chains_bijective s n)

end Fourier.RectangleSchedule.UnitGrid
